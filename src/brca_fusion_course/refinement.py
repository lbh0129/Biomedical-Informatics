"""Bounded continuation: preserve branch identity before the classification head.

The original course experiment is immutable. This module reuses its data and
metric utilities, and follows its optimization and nested-selection rules.
"""
from pathlib import Path
import argparse, json, math, time
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score
from . import experiment as base

ROOT, VIEWS = base.ROOT, base.VIEWS
METHODS = ('concat', 'concat_dropout')

class ConcatNetwork(nn.Module):
    def __init__(self, dims, method, config, candidate):
        super().__init__()
        if method not in METHODS:
            raise ValueError('Unknown refinement method')
        self.method = method
        self.views = tuple(VIEWS)
        h, e = config['hidden'], config['embedding']
        self.encoders = nn.ModuleDict({v: nn.Sequential(nn.Linear(2*dims[v],h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(candidate['dropout']), nn.Linear(h,e), nn.LayerNorm(e), nn.ReLU()) for v in self.views})
        self.head = nn.Sequential(nn.Linear(e*len(self.views),16), nn.ReLU(), nn.Dropout(candidate['dropout']), nn.Linear(16,2))
        self.modality_dropout = config['modality_dropout'] if method == 'concat_dropout' else 0.
        if not 0 <= self.modality_dropout <= 1:
            raise ValueError('Modality dropout must be a probability')

    def forward(self, values, masks):
        available = torch.stack([masks[v].bool().any(1) for v in self.views],1)
        keep = available.clone()
        if self.training and self.modality_dropout:
            # For 20% of patients, hide exactly one observed modality. Never
            # remove their last observed modality; natural missingness persists.
            drop = (torch.rand(len(keep),device=keep.device) < self.modality_dropout) & (keep.sum(1)>1)
            scores = torch.rand(keep.shape,device=keep.device).masked_fill(~keep,-1)
            chosen = scores.argmax(1)
            keep[torch.arange(len(keep),device=keep.device)[drop], chosen[drop]] = False
        encoded = torch.stack([self.encoders[v](torch.cat([values[v].masked_fill(~masks[v].bool(),0),masks[v]],1))*keep[:,i,None] for i,v in enumerate(self.views)],1)
        latent = encoded.flatten(1)
        return self.head(latent), keep.to(latent.dtype), latent

def train(dims,method,cfg,cand,seed,pair,y,valid_pair=None,vy=None,steps=None):
    """Same learning/early-stop policy as the frozen first course experiment."""
    base.seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model=ConcatNetwork(dims,method,cfg,cand).cuda()
    values,masks=base.tensors(pair)
    target=torch.as_tensor(y,dtype=torch.long,device='cuda')
    weights=torch.as_tensor(len(y)/(2*np.bincount(y,minlength=2)),dtype=torch.float32,device='cuda')
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.AdamW(model.parameters(),lr=cand['lr'],weight_decay=cand['weight_decay'])
    n=len(y);batch=cand['batch_size'];updates=0;best=-1.;best_steps=0;stale=0;state=None;history=[]
    start=time.perf_counter();torch.cuda.synchronize()
    epochs=cfg['max_epochs'] if steps is None else math.ceil(steps/math.ceil(n/batch))
    for epoch in range(epochs):
        model.train();order=torch.randperm(n,device='cuda');losses=[]
        for ix in order.split(batch):
            opt.zero_grad(set_to_none=True)
            logits,_,_=model({v:x[ix] for v,x in values.items()},{v:x[ix] for v,x in masks.items()})
            loss=loss_fn(logits,target[ix])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            updates+=1;losses.append(float(loss.detach()))
            if steps is not None and updates>=steps:break
        model.eval()
        with torch.no_grad():
            logits,_,_=model(values,masks)
            record=dict(epoch=epoch+1,updates=updates,optimization_loss=float(np.mean(losses)),train_eval_loss=float(loss_fn(logits,target)),train_macro_f1=float(f1_score(y,logits.argmax(1).cpu().numpy(),average='macro')))
            if valid_pair is not None:
                vl,_,_=model(*base.tensors(valid_pair));vt=torch.as_tensor(vy,device='cuda',dtype=torch.long)
                score=float(f1_score(vy,vl.argmax(1).cpu().numpy(),average='macro'))
                record.update(val_eval_loss=float(loss_fn(vl,vt)),val_macro_f1=score)
                if score>best+1e-12:
                    best=score;best_steps=updates;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};stale=0
                else:stale+=1
        history.append(record)
        if steps is None and stale>=cfg['patience']:break
        if steps is not None and updates>=steps:break
    torch.cuda.synchronize()
    cost=dict(optimization_seconds=time.perf_counter()-start,updates=updates,epochs=len(history),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),selected_updates=updates if steps is not None else best_steps)
    if steps is None:model.load_state_dict(state)
    return model,history,cost

def validate(df,y,cohort,splits,cfg):
    if set(df.method)!=set(cfg['methods']):raise ValueError('Missing/extra method')
    mapping={int(r):f for f,s in enumerate(splits) for r in s['outer_test']}
    for method in cfg['methods']:
        group=df[df.method==method]
        if set(group.seed)!=set(cfg['seeds']):raise ValueError('Wrong seed set')
        for seed in cfg['seeds']:
            a=group[group.seed==seed].sort_values('development_row')
            if a.development_row.tolist()!=list(range(len(y))):raise ValueError('Incomplete/duplicate patient rows')
            if not np.array_equal(a.y,y):raise ValueError('Labels differ from verified development data')
            if not np.array_equal(a.patient_id,cohort.PATIENT_ID):raise ValueError('Patient mismatch')
            if a.fold.tolist()!=[mapping[i] for i in range(len(y))]:raise ValueError('Fold mismatch')
            base.metrics(y,a[['p0','p1']].to_numpy())

def check_baseline(cfg):
    old=ROOT/cfg['baseline_run']
    p=json.loads((old/'frozen_protocol.json').read_text(encoding='utf-8'))
    for path,h in p['source_hashes'].items():
        if base.digest(path)!=h:raise ValueError('Baseline frozen source changed: '+path)
    for key in ['outer_folds','inner_folds','split_seed','seeds','inner_seed','input_scheme','mutation_features','hidden','embedding','max_epochs','patience','candidates']:
        if p['config'][key]!=cfg[key]:raise ValueError('Baseline protocol mismatch: '+key)
    expected=json.loads((old/'acceptance/checkpoint_checksums.json').read_text(encoding='utf-8'))
    for name,h in expected.items():
        if base.digest(old/'checkpoints'/name)!=h:raise ValueError('Baseline checkpoint changed')
    v=json.loads((old/'report/verification.json').read_text(encoding='utf-8'))
    if v['oof_sha256']!=base.digest(old/'private/seed_oof.csv'):raise ValueError('Baseline OOF changed')
    return old,p

def run(output,config):
    out=Path(output)
    if out.exists():raise FileExistsError('Existing results preserved; use a unique output')
    cfg=json.loads(Path(config).read_text(encoding='utf-8'))
    old,oldp=check_baseline(cfg)
    x,y,names,cohort,original=base.development_data();splits=base.nested_splits(y,cohort,cfg)
    base.validate_oof(pd.read_csv(old/'private/seed_oof.csv'),y,cohort,splits,oldp['config'])
    out.mkdir(parents=True)
    for n in ['checkpoints','private','logs']: (out/n).mkdir()
    sources=[Path(__file__),Path(config),Path(base.__file__),ROOT/'src/brca_fusion_deep/data.py',ROOT/'src/brca_fusion_deep_v3/data.py',ROOT/'src/brca_fusion/data.py',ROOT/'data/processed/tcga_brca_v1/prepared_checksums.json',ROOT/'requirements-deep-lock.txt',old/'frozen_protocol.json',old/'acceptance/checkpoint_checksums.json',old/'private/seed_oof.csv']
    base.write(out/'frozen_protocol.json',dict(config=cfg,source_hashes={str(p.resolve()):base.digest(p) for p in sources},classes=['IDC','ILC'],n=len(y),previous_results_seen=True))
    base.write(out/'environment.json',dict(python=base.platform.python_version(),torch=torch.__version__,gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda))
    torch.set_num_threads(4);start=time.perf_counter();costs=[];selected=[];predictions=[];prep_matches=[]
    for fold,s in enumerate(splits):
        t=time.perf_counter();inner=[]
        for a,b in s['inner']:
            prep=base.Preprocessor(cfg).fit(x,names,a,y)
            if set(a)&set(b) or set(a)&set(s['outer_test']):raise ValueError('Training overlap')
            inner.append((prep,prep.transform(x,a),y[a],prep.transform(x,b),y[b]))
        prep=base.Preprocessor(cfg).fit(x,names,s['outer_train'],y)
        prior=joblib.load(old/f'checkpoints/preprocessor_f{fold}.joblib')
        for attr in ['indices_','mean_','scale_','median_','names_']:
            for v in VIEWS:
                if not np.array_equal(getattr(prep,attr)[v],getattr(prior,attr)[v]):raise ValueError('Baseline input mismatch')
        prep_matches.append(dict(fold=fold,selected_features_and_statistics_identical=True))
        joblib.dump(prep,out/f'checkpoints/preprocessor_f{fold}.joblib')
        pair=prep.transform(x,s['outer_train']);test=prep.transform(x,s['outer_test']);dims={v:len(prep.names_[v]) for v in VIEWS};preptime=time.perf_counter()-t
        for method in METHODS:
            mt=time.perf_counter();scores=[];budgets=[]
            for ci,cand in enumerate(cfg['candidates']):
                cs=[];bs=[]
                for ii,(ip,tx,ty,vx,vy) in enumerate(inner):
                    m,h,c=train({v:len(ip.names_[v]) for v in VIEWS},method,cfg,cand,cfg['inner_seed'],tx,ty,vx,vy)
                    p,_=base.predict(m,vx);cs.append(base.metrics(vy,p)['macro_f1']);bs.append(c['selected_updates'])
                    pd.DataFrame(h).to_csv(out/f'logs/f{fold}_{method}_c{ci}_i{ii}.csv',index=False);del m
                scores.append(float(np.mean(cs)));budgets.append(bs)
            best=int(np.argmax(scores));cand=cfg['candidates'][best];steps=int(np.median(budgets[best]))
            rec=dict(fold=fold,method=method,candidate=cand,inner_scores=scores,outer_updates=steps,preprocessing_seconds=preptime);selected.append(rec)
            for seed in cfg['seeds']:
                m,h,c=train(dims,method,cfg,cand,seed,pair,y[s['outer_train']],steps=steps)
                ck=dict(state={k:v.cpu() for k,v in m.state_dict().items()},dims=dims,method=method,config=cfg,candidate=cand,seed=seed,fold=fold,classes=['IDC','ILC'],train_rows=s['outer_train'].tolist(),test_rows=s['outer_test'].tolist())
                path=out/f'checkpoints/{method}_f{fold}_s{seed}.pt';torch.save(ck,path)
                p,_=base.predict(m,test);loaded=torch.load(path,weights_only=False)
                restored=ConcatNetwork(dims,method,cfg,cand).cuda();restored.load_state_dict(loaded['state']);q,_=base.predict(restored,test)
                if not np.allclose(p,q,atol=1e-7,rtol=0):raise ValueError('Reload mismatch')
                c['reload_max_abs_error']=float(abs(p-q).max());costs.append(dict(method=method,fold=fold,seed=seed,**c))
                pd.DataFrame(h).to_csv(out/f'logs/f{fold}_{method}_s{seed}_outer.csv',index=False)
                for j,r in enumerate(s['outer_test']):predictions.append(dict(method=method,seed=seed,fold=fold,development_row=int(r),patient_id=cohort.iloc[r].PATIENT_ID,y=int(y[r]),p0=float(p[j,0]),p1=float(p[j,1])))
                del m,restored
            rec['method_end_to_end_seconds']=time.perf_counter()-mt
            pd.DataFrame(predictions).to_csv(out/'private/seed_oof.csv',index=False);pd.DataFrame(costs).to_csv(out/'costs.csv',index=False)
            base.write(out/'inner_selection.json',selected);base.write(out/'progress.json',dict(fold=fold,method=method,outer_models=len(costs),elapsed_seconds=time.perf_counter()-start))
            print(f'Completed fold {fold+1}/5 {method}; models={len(costs)}',flush=True)
    validate(pd.DataFrame(predictions),y,cohort,splits,cfg)
    for p,h in json.loads((out/'frozen_protocol.json').read_text(encoding='utf-8'))['source_hashes'].items():
        if base.digest(p)!=h:raise ValueError('Frozen source changed')
    base.write(out/'input_match.json',prep_matches)
    base.write(out/'training_complete.json',dict(outer_models=len(costs),seconds=time.perf_counter()-start,holdout_evaluated=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--config',required=True);a=p.parse_args();run(a.output,a.config)
