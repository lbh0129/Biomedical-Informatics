"""Frozen, bounded nested benchmark. Run results are never overwritten."""
from pathlib import Path
import argparse, copy, hashlib, json, math, platform, random, time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, precision_recall_fscore_support, average_precision_score, roc_auc_score
from xgboost import XGBClassifier
from brca_fusion.data import ROOT, VIEWS
from brca_fusion_deep.data import development_data, nested_splits
from brca_fusion_deep_v3.data import Preprocessor

DEEP = ('gated', 'equal', 'rna', 'rna_rppa')

def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

class GatedNetwork(nn.Module):
    def __init__(self, dims, method, config, candidate):
        super().__init__()
        self.method = method
        self.views = ('mRNA',) if method == 'rna' else ('mRNA','RPPA') if method == 'rna_rppa' else tuple(VIEWS)
        h, e = config['hidden'], config['embedding']
        self.encoders = nn.ModuleDict({v: nn.Sequential(nn.Linear(2*dims[v],h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(candidate['dropout']), nn.Linear(h,e), nn.LayerNorm(e), nn.ReLU()) for v in self.views})
        self.gate = nn.Linear(e*len(self.views),len(self.views)) if method in ('gated','rna_rppa') else None
        self.head = nn.Sequential(nn.Linear(e,16), nn.ReLU(), nn.Dropout(candidate['dropout']), nn.Linear(16,2))

    def forward(self, values, masks):
        available = torch.stack([masks[v].bool().any(1) for v in self.views],1)
        encoded = torch.stack([self.encoders[v](torch.cat([values[v].masked_fill(~masks[v].bool(),0),masks[v]],1))*available[:,i,None] for i,v in enumerate(self.views)],1)
        scores = self.gate(encoded.flatten(1)) if self.gate is not None else torch.zeros_like(available,dtype=encoded.dtype)
        scores = scores.masked_fill(~available,-1e4)
        weights = scores.softmax(1)*available
        weights = weights/weights.sum(1,keepdim=True).clamp_min(1e-9)
        latent = (encoded*weights[:,:,None]).sum(1)
        return self.head(latent), weights, latent

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    if p.shape != (len(y),2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not np.allclose(p.sum(1),1,atol=1e-6):
        raise ValueError('Invalid class probabilities; order must be IDC, ILC')
    pred=p.argmax(1)
    pr,re,f,_=precision_recall_fscore_support(y,pred,labels=[0,1],zero_division=0)
    return dict(macro_f1=float(f1_score(y,pred,average='macro')),balanced_accuracy=float(balanced_accuracy_score(y,pred)),accuracy=float(accuracy_score(y,pred)),ilc_precision=float(pr[1]),ilc_recall=float(re[1]),ilc_f1=float(f[1]),ilc_auprc=float(average_precision_score(y,p[:,1])),roc_auc=float(roc_auc_score(y,p[:,1])))

def tensors(pair,device='cuda'):
    return tuple({v:torch.as_tensor(a,device=device) for v,a in group.items()} for group in pair)

def predict(model,pair):
    model.eval()
    with torch.no_grad():
        logits,gates,_=model(*tensors(pair))
    return logits.softmax(1).cpu().numpy(),gates.cpu().numpy()

def train(dims,method,cfg,cand,seed,train_pair,y,valid_pair=None,vy=None,steps=None):
    seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model=GatedNetwork(dims,method,cfg,cand).cuda()
    values,masks=tensors(train_pair); target=torch.as_tensor(y,dtype=torch.long,device='cuda')
    weights=torch.as_tensor(len(y)/(2*np.bincount(y,minlength=2)),dtype=torch.float32,device='cuda')
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=cand['lr'],weight_decay=cand['weight_decay'])
    n=len(y); batch=cand['batch_size']; updates=0; best=-1.; best_steps=0; stale=0; best_state=None; history=[]
    start=time.perf_counter(); torch.cuda.synchronize()
    epochs=cfg['max_epochs'] if steps is None else math.ceil(steps/math.ceil(n/batch))
    for epoch in range(epochs):
        model.train(); order=torch.randperm(n,device='cuda'); losses=[]
        for ix in order.split(batch):
            opt.zero_grad(set_to_none=True)
            logits,_,_=model({v:x[ix] for v,x in values.items()},{v:x[ix] for v,x in masks.items()})
            loss=loss_fn(logits,target[ix])
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            updates+=1; losses.append(float(loss.detach()))
            if steps is not None and updates>=steps: break
        model.eval()
        with torch.no_grad():
            tr_logits,_,_=model(values,masks)
            record=dict(epoch=epoch+1,updates=updates,optimization_loss=float(np.mean(losses)),train_eval_loss=float(loss_fn(tr_logits,target)),train_macro_f1=float(f1_score(y,tr_logits.argmax(1).cpu().numpy(),average='macro')))
            if valid_pair is not None:
                vl,_,_=model(*tensors(valid_pair)); vt=torch.as_tensor(vy,device='cuda',dtype=torch.long)
                score=float(f1_score(vy,vl.argmax(1).cpu().numpy(),average='macro'))
                record.update(val_eval_loss=float(loss_fn(vl,vt)),val_macro_f1=score)
                if score>best+1e-12:
                    best=score; best_steps=updates; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
                else: stale+=1
        history.append(record)
        if steps is None and stale>=cfg['patience']: break
        if steps is not None and updates>=steps: break
    torch.cuda.synchronize()
    cost=dict(optimization_seconds=time.perf_counter()-start,updates=updates,epochs=len(history),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if steps is None:
        model.load_state_dict(best_state); cost['selected_updates']=best_steps
    else: cost['selected_updates']=updates
    return model,history,cost

def flat(pair,views=VIEWS):
    values,masks=pair
    return np.concatenate([np.concatenate([values[v],masks[v]],1) for v in views],1)

def classic(method,candidate,train_pair,y,seed=2026):
    if method=='xgb':
        m=XGBClassifier(n_estimators=160,max_depth=candidate,learning_rate=.05,n_jobs=4,random_state=seed,scale_pos_weight=float((y==0).sum()/(y==1).sum()),tree_method='hist')
        return m.fit(flat(train_pair),y)
    lr=lambda:LogisticRegression(C=candidate,class_weight='balanced',max_iter=3000,solver='lbfgs',random_state=seed)
    if method=='late_lr': return {v:lr().fit(flat(train_pair,[v]),y) for v in VIEWS}
    return lr().fit(flat(train_pair),y)

def classic_predict(m,pair):
    if isinstance(m,dict): return np.mean([m[v].predict_proba(flat(pair,[v])) for v in VIEWS],axis=0)
    return m.predict_proba(flat(pair))

def validate_oof(df,y,cohort,splits,cfg):
    if set(df.method)!=set(cfg['methods']): raise ValueError('Missing or extra method')
    fold_map={int(r):f for f,s in enumerate(splits) for r in s['outer_test']}
    for method in cfg['methods']:
        sub=df[df.method==method]; seeds=cfg['seeds'] if method in DEEP else [cfg['inner_seed']]
        if set(sub.seed)!=set(seeds): raise ValueError('Seed set mismatch')
        for seed in seeds:
            a=sub[sub.seed==seed].sort_values('development_row')
            if a.development_row.tolist()!=list(range(len(y))): raise ValueError('Missing, extra or duplicate patient')
            if not np.array_equal(a.y,y): raise ValueError('True-label anchor mismatch')
            if not np.array_equal(a.patient_id,cohort.PATIENT_ID): raise ValueError('Patient identity mismatch')
            if a.fold.tolist()!=[fold_map[i] for i in range(len(y))]: raise ValueError('Fold identity mismatch')
            metrics(y,a[['p0','p1']].to_numpy())

def run(output,config):
    out=Path(output)
    if out.exists(): raise FileExistsError('Use a new output directory; existing run preserved')
    cfg=json.loads(Path(config).read_text())
    matrices,y,names,cohort,original=development_data()
    splits=nested_splits(y,cohort,cfg)
    out.mkdir(parents=True); (out/'checkpoints').mkdir(); (out/'private').mkdir(); (out/'logs').mkdir()
    sources=[ROOT/'src/brca_fusion_course/experiment.py',Path(config),ROOT/'src/brca_fusion_deep/data.py',ROOT/'src/brca_fusion_deep_v3/data.py',ROOT/'src/brca_fusion/data.py',ROOT/'data/processed/tcga_brca_v1/prepared_checksums.json',ROOT/'requirements-deep-lock.txt']
    write(out/'frozen_protocol.json',dict(config=cfg,source_hashes={str(p.resolve()):digest(p) for p in sources},classes=['IDC','ILC'],development_n=len(y),scope=cfg['scope']))
    write(out/'environment.json',dict(python=platform.python_version(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability()))
    pd.DataFrame([dict(development_row=int(r),original_row=int(original[r]),patient_id=cohort.iloc[r].PATIENT_ID,y=int(y[r]),fold=f) for f,s in enumerate(splits) for r in s['outer_test']]).to_csv(out/'private/splits.csv',index=False)
    predictions=[]; costs=[]; selected=[]
    torch.set_num_threads(4)
    start=time.perf_counter()
    for fold,s in enumerate(splits):
        preprocessing_start=time.perf_counter()
        inner=[]
        for a,b in s['inner']:
            prep=Preprocessor(cfg).fit(matrices,names,a,y)
            if set(prep.fit_indices_)&set(b) or set(prep.fit_indices_)&set(s['outer_test']): raise ValueError('Preprocessing scope overlap')
            inner.append((prep,prep.transform(matrices,a),y[a],prep.transform(matrices,b),y[b]))
        prep=Preprocessor(cfg).fit(matrices,names,s['outer_train'],y)
        joblib.dump(prep,out/f'checkpoints/preprocessor_f{fold}.joblib')
        train_pair=prep.transform(matrices,s['outer_train']); test_pair=prep.transform(matrices,s['outer_test'])
        dims={v:len(prep.names_[v]) for v in VIEWS}
        prep_seconds=time.perf_counter()-preprocessing_start
        for method in cfg['methods']:
            method_start=time.perf_counter(); choices=cfg['candidates'] if method in DEEP else ([2,3] if method=='xgb' else [.01,.1]); scores=[]; budgets=[]
            for ci,cand in enumerate(choices):
                cs=[]; bs=[]
                for ii,(ip,tx,ty,vx,vy) in enumerate(inner):
                    if method in DEEP:
                        model,hist,cost=train({v:len(ip.names_[v]) for v in VIEWS},method,cfg,cand,cfg['inner_seed'],tx,ty,vx,vy)
                        p,_=predict(model,vx); bs.append(cost['selected_updates']); del model
                        pd.DataFrame(hist).to_csv(out/f'logs/f{fold}_{method}_c{ci}_i{ii}.csv',index=False)
                    else: p=classic_predict(classic(method,cand,tx,ty),vx)
                    cs.append(metrics(vy,p)['macro_f1'])
                scores.append(float(np.mean(cs))); budgets.append(bs)
            best=int(np.argmax(scores)); cand=choices[best]; steps=int(np.median(budgets[best])) if method in DEEP else None
            rec=dict(fold=fold,method=method,candidate=cand,inner_scores=scores,outer_updates=steps,preprocessing_seconds=prep_seconds)
            selected.append(rec); write(out/'inner_selection.json',selected)
            for seed in cfg['seeds'] if method in DEEP else [cfg['inner_seed']]:
                if method in DEEP:
                    model,hist,cost=train(dims,method,cfg,cand,seed,train_pair,y[s['outer_train']],steps=steps)
                    ck=dict(state={k:v.cpu() for k,v in model.state_dict().items()},dims=dims,method=method,config=cfg,candidate=cand,seed=seed,fold=fold,classes=['IDC','ILC'],train_rows=s['outer_train'].tolist(),test_rows=s['outer_test'].tolist())
                    torch.save(ck,out/f'checkpoints/{method}_f{fold}_s{seed}.pt')
                    p,gates=predict(model,test_pair)
                    loaded=torch.load(out/f'checkpoints/{method}_f{fold}_s{seed}.pt',weights_only=False)
                    restored=GatedNetwork(dims,method,cfg,cand).cuda(); restored.load_state_dict(loaded['state']); q,_=predict(restored,test_pair)
                    if not np.allclose(p,q,atol=1e-7,rtol=0): raise ValueError('Checkpoint replay mismatch')
                    cost['replay_max_abs_error']=float(np.max(np.abs(p-q)))
                    pd.DataFrame(hist).to_csv(out/f'logs/f{fold}_{method}_s{seed}_outer.csv',index=False)
                    del model,restored
                else:
                    t=time.perf_counter(); model=classic(method,cand,train_pair,y[s['outer_train']],seed); p=classic_predict(model,test_pair)
                    joblib.dump(model,out/f'checkpoints/{method}_f{fold}.joblib'); q=classic_predict(joblib.load(out/f'checkpoints/{method}_f{fold}.joblib'),test_pair)
                    if not np.allclose(p,q,atol=1e-7): raise ValueError('Classic replay mismatch')
                    cost=dict(optimization_seconds=time.perf_counter()-t,replay_max_abs_error=float(np.max(abs(p-q))))
                costs.append(dict(fold=fold,method=method,seed=seed,**cost))
                for j,r in enumerate(s['outer_test']): predictions.append(dict(method=method,seed=seed,fold=fold,development_row=int(r),patient_id=cohort.iloc[r].PATIENT_ID,y=int(y[r]),p0=float(p[j,0]),p1=float(p[j,1])))
            rec['method_end_to_end_seconds']=time.perf_counter()-method_start
            pd.DataFrame(predictions).to_csv(out/'private/seed_oof.csv',index=False)
            pd.DataFrame(costs).to_csv(out/'costs.csv',index=False)
            write(out/'progress.json',dict(fold=fold,method=method,completed_outer_models=len(costs),elapsed_seconds=time.perf_counter()-start))
            print(f'Completed fold {fold+1}/5 {method}; outer models {len(costs)}',flush=True)
    df=pd.DataFrame(predictions); validate_oof(df,y,cohort,splits,cfg)
    write(out/'inner_selection.json',selected)
    for p,h in json.loads((out/'frozen_protocol.json').read_text())['source_hashes'].items():
        if digest(p)!=h: raise ValueError('Frozen dependency changed')
    write(out/'training_complete.json',dict(outer_models=len(costs),seconds=time.perf_counter()-start,truth_anchor=True,holdout_evaluated=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',required=True); parser.add_argument('--config',default=str(ROOT/'configs/course_gated.json')); args=parser.parse_args(); run(args.output,args.config)
