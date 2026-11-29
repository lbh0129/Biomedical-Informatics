"""True-label anchored replay and complete reporting of the bounded refinement."""
from pathlib import Path
import argparse,json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from . import experiment as b
from . import refinement as r

LABELS={'concat':'三分支拼接网络','concat_dropout':'拼接＋模态遮蔽训练','gated':'原门控融合网络','equal':'原等权融合网络','rna':'RNA 单分支网络','rna_rppa':'RNA＋蛋白网络','lr':'同输入逻辑回归','xgb':'同输入 XGBoost','late_lr':'后期融合 LR'}

def md_table(columns,rows):
    return '\n'.join('| '+' | '.join(map(str,z))+' |' for z in [columns,['---']*len(columns)]+rows)

def feature_rows(frame):
    return [[v['view'],v['feature'].replace('|',' / '),str(int(v['appearing_folds']))+'/5',f"{v['mean_normalized_rank']:.4f}",f"{v['mean_raw_score']:.6g}"] for _,v in frame.iterrows()]

def verify_ck(ck,method,seed,fold,split):
    if ck['classes']!=['IDC','ILC'] or ck['method']!=method or ck['seed']!=seed or ck['fold']!=fold:
        raise ValueError('Checkpoint class/method/seed/fold mismatch')
    if ck['train_rows']!=split['outer_train'].tolist() or ck['test_rows']!=split['outer_test'].tolist():
        raise ValueError('Checkpoint patient scope mismatch')

def replay_error(df,method,fold,seed,rows,p):
    a=df[(df.method==method)&(df.fold==fold)&(df.seed==seed)].set_index('development_row').loc[rows,['p0','p1']].to_numpy()
    err=float(abs(a-p).max())
    if err>1e-7:raise ValueError('Saved/replayed predictions differ')
    return dict(method=method,fold=fold,seed=seed,max_abs_error=err)

def generate(run,output=None):
    run=Path(run);out=Path(output) if output else run/'report'
    if out.exists():raise FileExistsError('Existing report preserved')
    if not (run/'training_complete.json').exists():raise ValueError('Training not complete')
    protocol=json.loads((run/'frozen_protocol.json').read_text(encoding='utf-8'));cfg=protocol['config']
    for p,h in protocol['source_hashes'].items():
        if b.digest(p)!=h:raise ValueError('Frozen source mismatch: '+p)
    old,oldp=r.check_baseline(cfg)
    x,y,names,cohort,_=b.development_data();splits=b.nested_splits(y,cohort,cfg)
    current=pd.read_csv(run/'private/seed_oof.csv');previous=pd.read_csv(old/'private/seed_oof.csv')
    r.validate(current,y,cohort,splits,cfg);b.validate_oof(previous,y,cohort,splits,oldp['config'])
    out.mkdir(parents=True);(out/'figures').mkdir();replay=[];perturb=[];importance=[]
    torch.set_num_threads(4)
    for fold,s in enumerate(splits):
        prep=joblib.load(run/f'checkpoints/preprocessor_f{fold}.joblib')
        prior=joblib.load(old/f'checkpoints/preprocessor_f{fold}.joblib')
        if not np.array_equal(prep.fit_indices_,s['outer_train']) or not np.array_equal(prior.fit_indices_,s['outer_train']):raise ValueError('Preprocessing scope mismatch')
        pair=prep.transform(x,s['outer_test']);oldpair=prior.transform(x,s['outer_test'])
        for i in [0,1]:
            for v in b.VIEWS:
                if not np.array_equal(pair[i][v],oldpair[i][v]):raise ValueError('Input reuse mismatch')
        for method in oldp['config']['methods']:
            for seed in cfg['seeds'] if method in b.DEEP else [cfg['inner_seed']]:
                if method in b.DEEP:
                    ck=torch.load(old/f'checkpoints/{method}_f{fold}_s{seed}.pt',weights_only=False);verify_ck(ck,method,seed,fold,s)
                    m=b.GatedNetwork(ck['dims'],method,oldp['config'],ck['candidate']).cuda();m.load_state_dict(ck['state']);p,_=b.predict(m,oldpair)
                else:
                    m=joblib.load(old/f'checkpoints/{method}_f{fold}.joblib');p=b.classic_predict(m,oldpair)
                replay.append(dict(source='previous',**replay_error(previous,method,fold,seed,s['outer_test'],p)))
                if method=='gated':
                    for v in b.VIEWS:
                        vals={a:z.copy() for a,z in pair[0].items()};masks={a:z.copy() for a,z in pair[1].items()};vals[v][:]=0;masks[v][:]=0
                        pp,_=b.predict(m,(vals,masks))
                        for j,row in enumerate(s['outer_test']):perturb.append(dict(method=method,removed_view=v,seed=seed,row=int(row),p0=float(pp[j,0]),p1=float(pp[j,1])))
                del m
        for method in cfg['methods']:
            for seed in cfg['seeds']:
                ck=torch.load(run/f'checkpoints/{method}_f{fold}_s{seed}.pt',weights_only=False);verify_ck(ck,method,seed,fold,s)
                m=r.ConcatNetwork(ck['dims'],method,cfg,ck['candidate']).cuda();m.load_state_dict(ck['state']);p,_=b.predict(m,pair)
                replay.append(dict(source='new',**replay_error(current,method,fold,seed,s['outer_test'],p)))
                for v in b.VIEWS:
                    vals={a:z.copy() for a,z in pair[0].items()};masks={a:z.copy() for a,z in pair[1].items()};vals[v][:]=0;masks[v][:]=0
                    pp,_=b.predict(m,(vals,masks))
                    for j,row in enumerate(s['outer_test']):perturb.append(dict(method=method,removed_view=v,seed=seed,row=int(row),p0=float(pp[j,0]),p1=float(pp[j,1])))
                if seed==cfg['seeds'][0]:
                    values,masks=b.tensors(pair)
                    for v in values:values[v].requires_grad_(True)
                    logits,_,_=m(values,masks);gradient=torch.autograd.grad((logits[:,1]-logits[:,0]).sum(),list(values.values()))
                    for v,derivative in zip(values,gradient):
                        if v=='mutation':
                            scores=[]
                            with torch.no_grad():
                                for j in range(values[v].shape[1]):
                                    one={a:z.detach().clone() for a,z in values.items()};zero={a:z.detach().clone() for a,z in values.items()};one[v][:,j]=1;zero[v][:,j]=0
                                    delta=(m(one,masks)[0].softmax(1)[:,1]-m(zero,masks)[0].softmax(1)[:,1]).abs()
                                    scores.append(float((delta*masks[v][:,j]).sum()/masks[v][:,j].sum().clamp_min(1)))
                            scores=np.array(scores);definition='observed-only mean absolute P(ILC) difference, mutation 0 versus 1'
                        else:
                            scores=(derivative*values[v]*masks[v]).abs().mean(0).detach().cpu().numpy();definition='absolute gradient-times-standardized-input, ILC-IDC margin'
                        order=np.argsort(-scores,kind='stable');ranks=np.empty(len(scores),int);ranks[order]=np.arange(1,len(scores)+1)
                        for feature,score,rank in zip(prep.names_[v],scores,ranks):importance.append(dict(method=method,fold=fold,seed=seed,view=v,feature=feature,score=float(score),rank=int(rank),normalized_rank=float((rank-1)/max(1,len(scores)-1)),definition=definition))
                del m
        print(f'Replayed fold {fold+1}/5, including previous reference models',flush=True)
    pd.DataFrame(replay).to_csv(out/'replay.csv',index=False)
    df=pd.concat([current,previous],ignore_index=True);ensemble={};summ=[];foldrows=[];seedrows=[]
    for method in list(cfg['methods'])+oldp['config']['methods']:
        a=df[df.method==method];p=a.groupby('development_row')[['p0','p1']].mean().reindex(range(len(y))).to_numpy();ensemble[method]=p
        summ.append(dict(method=method,label=LABELS[method],**b.metrics(y,p)))
        for fold,s in enumerate(splits):foldrows.append(dict(method=method,fold=fold,**b.metrics(y[s['outer_test']],p[s['outer_test']])))
        for seed,a in a.groupby('seed'):seedrows.append(dict(method=method,seed=int(seed),**b.metrics(y,a.sort_values('development_row')[['p0','p1']].to_numpy())))
    summary=pd.DataFrame(summ);summary.to_csv(out/'comparison.csv',index=False);pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False);pd.DataFrame(seedrows).to_csv(out/'seed_metrics.csv',index=False)
    cm={m:confusion_matrix(y,p.argmax(1),labels=[0,1]).tolist() for m,p in ensemble.items()};b.write(out/'confusion.json',cm)
    rng=np.random.default_rng(cfg['bootstrap_seed']);deltas={tuple(c):[] for c in cfg['primary_contrasts']};groups=[np.flatnonzero(y==c) for c in [0,1]]
    for i in range(cfg['bootstrap_repeats']):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);values={k:f1_score(y[ix],p[ix].argmax(1),average='macro') for k,p in ensemble.items() if any(k in c for c in deltas)}
        for (a,c),v in deltas.items():v.append(values[a]-values[c])
    paired=[];alpha=.05/len(deltas)
    for (a,c),v in deltas.items():
        lo,hi=np.quantile(v,[alpha/2,1-alpha/2]);paired.append(dict(candidate=a,reference=c,macro_f1_delta=b.metrics(y,ensemble[a])['macro_f1']-b.metrics(y,ensemble[c])['macro_f1'],simultaneous_ci_low=lo,simultaneous_ci_high=hi))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    pr=[]
    for (method,view),a in pd.DataFrame(perturb).groupby(['method','removed_view']):
        p=a.groupby('row')[['p0','p1']].mean().reindex(range(len(y))).to_numpy();pr.append(dict(method=method,removed_view=view,**b.metrics(y,p)))
    masks=pd.DataFrame(pr);masks.to_csv(out/'modality_masking.csv',index=False)
    imp=pd.DataFrame(importance);imp.to_csv(out/'feature_attribution_by_fold.csv',index=False)
    agg=imp.groupby(['method','view','feature']).agg(appearing_folds=('fold','nunique'),mean_normalized_rank=('normalized_rank','mean'),mean_raw_score=('score','mean')).reset_index().sort_values(['method','view','mean_normalized_rank']);agg.to_csv(out/'feature_attribution.csv',index=False)
    gaps=[]
    for source,folder in [('previous',old),('new',run)]:
        for entry in json.loads((folder/'inner_selection.json').read_text(encoding='utf-8')):
            if source=='previous' and entry['method']!='gated':continue
            ci=cfg['candidates'].index(entry['candidate'])
            for ii in range(3):
                h=pd.read_csv(folder/f"logs/f{entry['fold']}_{entry['method']}_c{ci}_i{ii}.csv");row=h.iloc[int(h.val_macro_f1.argmax())]
                gaps.append(dict(method=entry['method'],fold=entry['fold'],inner=ii,**{k:float(row[k]) for k in ['updates','train_eval_loss','val_eval_loss','train_macro_f1','val_macro_f1']}))
    gaps=pd.DataFrame(gaps);gaps.to_csv(out/'chosen_inner_diagnostics.csv',index=False)
    costs=pd.concat([pd.read_csv(run/'costs.csv'),pd.read_csv(old/'costs.csv')]);costs.to_csv(out/'all_outer_costs.csv',index=False)
    plot(out,summary,pd.DataFrame(foldrows),masks,gaps,cm)
    verify=dict(status='passed',new_models_replayed=sum(a['source']=='new' for a in replay),previous_models_replayed=sum(a['source']=='previous' for a in replay),max_abs_error=max(a['max_abs_error'] for a in replay),true_labels_checked=True,input_identity_checked=True,frozen_sources_checked=True,historical_holdout_evaluated=False,report_source_sha256=b.digest(__file__),current_oof_sha256=b.digest(run/'private/seed_oof.csv'),previous_oof_sha256=b.digest(old/'private/seed_oof.csv'))
    b.write(out/'verification.json',verify)
    summary_md(out,run,cfg,summary,pd.DataFrame(paired),masks,gaps,costs,agg,verify)
    print(summary[['method','macro_f1','ilc_recall']].to_string(index=False),flush=True)

def plot(out,summary,folds,masks,gaps,cm):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
    ids=['concat','concat_dropout','gated','rna','lr','xgb','late_lr'];s=summary.set_index('method').loc[ids]
    fig,ax=plt.subplots(figsize=(9,5));ax.barh(s.label[::-1],s.macro_f1[::-1],color=['#A62D3D' if k=='concat' else '#7893B8' for k in s.index[::-1]]);ax.set_xlim(0,1);ax.set_xlabel('Macro-F1（628位患者 OOF）')
    for i,v in enumerate(s.macro_f1[::-1]):ax.text(v+.01,i,f'{v:.4f}',va='center')
    fig.tight_layout();fig.savefig(out/'figures/benchmark.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6));methods=['gated','concat','concat_dropout']
    for i,m in enumerate(methods):
        a=folds[folds.method==m];axes[0].scatter(np.repeat(i,5),a.macro_f1,color='#002E73',s=32)
    axes[0].set_xticks(range(3),[LABELS[m] for m in methods],rotation=12);axes[0].set_ylabel('各外层折 Macro-F1')
    ga=gaps.groupby('method').mean(numeric_only=True).loc[methods];xx=np.arange(3)
    axes[1].bar(xx-.18,ga.train_macro_f1,.36,label='训练（eval模式）',color='#7893B8');axes[1].bar(xx+.18,ga.val_macro_f1,.36,label='内层验证',color='#002E73');axes[1].set_xticks(xx,[LABELS[m] for m in methods],rotation=12);axes[1].legend();axes[1].set_ylim(0,1);axes[1].set_ylabel('所选内层checkpoint平均 Macro-F1')
    fig.tight_layout();fig.savefig(out/'figures/stability_and_gap.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4));xx=np.arange(3)
    for i,m in enumerate(methods):ax.bar(xx+(i-1)*.24,masks[masks.method==m].set_index('removed_view').loc[list(b.VIEWS),'macro_f1'],.24,label=LABELS[m])
    ax.set_xticks(xx,['遮蔽RNA','遮蔽RPPA','遮蔽突变']);ax.set_ylim(0,1);ax.set_ylabel('固定模型输入遮蔽后的 Macro-F1');ax.legend(fontsize=9);fig.tight_layout();fig.savefig(out/'figures/modality_masking.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(5.2,4.2));matrix=np.array(cm['concat']);ax.imshow(matrix,cmap='Blues');ax.set_xticks([0,1],['IDC','ILC']);ax.set_yticks([0,1],['IDC','ILC']);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别');ax.set_title('三分支拼接网络：628人 OOF')
    for (i,j),v in np.ndenumerate(matrix):ax.text(j,i,str(v),ha='center',va='center',fontsize=22,color='white' if v>matrix.max()/2 else '#002E73')
    fig.tight_layout();fig.savefig(out/'figures/confusion.png');plt.close(fig)

def summary_md(out,run,cfg,s,paired,masks,gaps,costs,agg,verification):
    rows=[[v.label,*[f'{v[k]:.4f}' for k in ['macro_f1','balanced_accuracy','ilc_precision','ilc_recall','ilc_auprc','roc_auc','accuracy']]] for _,v in s.iterrows()]
    pc=[[LABELS[v.candidate]+' − '+LABELS[v.reference],f'{v.macro_f1_delta:+.6f}',f'[{v.simultaneous_ci_low:.6f}, {v.simultaneous_ci_high:.6f}]'] for _,v in paired.iterrows()]
    mm=[[LABELS[v.method],v.removed_view,f'{v.macro_f1:.4f}'] for _,v in masks.iterrows()]
    gg=gaps.groupby('method').mean(numeric_only=True)
    cr=costs[costs.method.isin(['concat','concat_dropout','gated'])].groupby('method').agg(parameters=('parameters','first'),seconds=('optimization_seconds','sum'),memory=('peak_allocated_mib','max'))
    completion=json.loads((run/'training_complete.json').read_text(encoding='utf-8'))
    refs=agg[(agg['method']=='concat') & agg.feature.str.startswith(('CDH1|','CTNNB1|'))]
    text=f'''# 三分支融合网络：有限迭代实验报告

## 为什么改

此前门控模型给RNA约96%的平均权重；训练与内层验证也存在差距。这些观察提示融合压缩与单模态依赖值得检查，但不直接证明门控造成了性能差距。本轮在查看新外层结果之前固定两个候选和全部比较，不增加搜索范围。

## 问题、数据与结构

任务仍是以同一患者的mRNA、RPPA蛋白和体细胞突变预测IDC/ILC病理类别。628位开发患者（511 IDC、117 ILC）；原历史158人不再评价。特征选择、缺失处理、数据标准化均在相应训练范围拟合。标签来自临床ONCOTREE记录，RNA监督筛选也仅使用训练标签。

主要模型是三分支拼接网络，预先确定，不按外层最高分更换。每个分支继续使用128→32两层编码器，将三组32维表示按固定顺序拼成96维，再由96→16→2分类头联合分类。没有跨模态注意力或生物通路约束，不使用这些名称包装普通网络。拼接保留每组32维表示的身份，并非原始基因信息无损保存。观测掩码、独立RPPA assay和突变0/1语义沿用原处理。

第二个候选结构相同，仅在训练时对20%的患者随机隐藏一个已观测模态，且至少保留一个已观测模态。该操作在分支表示处置零，概率预先固定；推理时关闭。它检验冗余学习和遮蔽鲁棒性，不强制三组学权重相等。

## 公平评价

相同5×3嵌套划分、三个种子、两组优化配置、内层Macro-F1早停与中位更新预算。每种方法独立选参。对原模型的复用同时核对源码、数据、检查点哈希、输入统计、患者范围及预测回放；没有重训原75个外层模型。本次新增30个外层模型。输入与特征统计在五个外层折逐项完全一致。

本轮及此前OOF都已用于方法开发，所以仍是探索性迭代；嵌套验证约束本轮选参，但不恢复全新独立确认性。

## 完整结果

{md_table(['方法','Macro-F1','均衡准确率','ILC精确率','ILC召回','ILC AUPRC','ROC-AUC','Accuracy'],rows)}

四个预声明比较使用患者级配对、类别分层bootstrap（两类人数固定），2000次、种子{cfg['bootstrap_seed']}、Bonferroni四项比较族。条件于已拟合OOF，不含完整重训练或多轮开发不确定性。

{md_table(['比较','Macro-F1差值','校正后95%区间'],pc)}

不能仅凭点估计宣称可靠提升；区间跨零时证据不足。两候选各自选参，差异评价当前有限预算下的完整流程，并非孤立改变一条连接的因果效应。

## 模态依赖与训练差距

{md_table(['固定模型','遮蔽模态','Macro-F1'],mm)}

以上是模型固定后的输入遮蔽，不是重新训练后的组学消融，也不是生物实验。当前训练遮蔽仅模拟一种缺失机制；不能泛化到所有真实缺失分布。

{md_table(['模型','平均训练F1（eval）','平均内层验证F1'],[[LABELS[m],f'{v.train_macro_f1:.4f}',f'{v.val_macro_f1:.4f}'] for m,v in gg.iterrows()])}

上述为所选配置在15个有重叠的内层任务的最佳checkpoint，不是15个独立外部实验。训练—验证差距仍需结合外层结果解释，不能以训练损失有限宣称可靠收敛。

## 本轮模型自己的生物解释

归因对应本轮两个新模型，各使用预先指定seed2026的五个外层折。连续值采用绝对梯度×标准化输入，突变使用仅在已观测位置计算的0/1翻转概率差。不同量纲不跨组学直接比较。聚合表仅在出现折取平均，并保留选入折数。主模型相关标志物如下：

{md_table(['模态','特征','选入折数','平均标准化排名（0最佳）','平均原始敏感性'],feature_rows(refs))}

CDH1/E-cadherin与小叶癌的关系可与[Ciriello等，Cell 2015](https://pubmed.ncbi.nlm.nih.gov/26451490/)核对。该文献和本项目可能共享TCGA来源，不能作为独立验证；归因也不证明致病机制。未选入、低模型敏感性和生物学无效是不同结论。本轮不依据其他高排名基因编造新机制。

## 成本与回放

{md_table(['模型','可训练参数','15个外层模型优化阶段合计秒','峰值分配显存MiB'],[[LABELS[m],str(int(v.parameters)),f'{v.seconds:.2f}',f'{v.memory:.2f}'] for m,v in cr.iterrows()])}

优化阶段包含Python和eval指标计算等开销，不是纯GPU算子耗时。新两方法完整训练墙钟{completion['seconds']:.1f}秒，含内层搜索、预处理和保存；不能与上述仅外层优化计时混排。显存指PyTorch分配峰值，不是整卡占用。

本次重新加载30个新模型和75个已有参照模型，最大概率误差{verification['max_abs_error']}。真实标签、患者/折/种子、类别顺序及原来源指纹均核对。所有原报告及训练源保持原样。

## 文件

- comparison.csv：完整指标；seed_metrics.csv与fold_metrics.csv：种子与折间结果。
- paired.csv：全部四项预声明比较；modality_masking.csv：固定模型输入扰动。
- feature_attribution_by_fold.csv与feature_attribution.csv：新模型归因及出现折数。
- chosen_inner_diagnostics.csv：同一checkpoint的训练/验证评价。
- replay.csv与verification.json：此次真实回放证据。
- ../checkpoints/及../private/：仅本机保存，包含模型与患者级OOF，不提交Git。
'''
    (out/'实验报告.md').write_text(text,encoding='utf-8',newline='\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--output');a=p.parse_args();generate(a.run,a.output)
