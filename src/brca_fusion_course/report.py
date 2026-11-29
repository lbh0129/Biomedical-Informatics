"""Read-only checkpoint replay, local interpretation and aggregate reporting."""
from pathlib import Path
import argparse, json, time
import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score
from .experiment import ROOT,VIEWS,DEEP,digest,development_data,nested_splits,validate_oof,metrics,GatedNetwork,predict,tensors,classic_predict,write

LABELS={'gated':'门控融合网络','equal':'等权融合网络','rna':'RNA 单分支网络','rna_rppa':'RNA＋蛋白网络','lr':'同输入逻辑回归','xgb':'同输入 XGBoost','late_lr':'后期融合 LR'}

def generate(run):
    run=Path(run)
    if not (run/'training_complete.json').exists(): raise ValueError('Training has not completed')
    out=run/'report'
    if out.exists(): raise FileExistsError('Report exists; preserve it and use a new explicit output revision')
    protocol=json.loads((run/'frozen_protocol.json').read_text());cfg=protocol['config']
    for p,h in protocol['source_hashes'].items():
        if digest(p)!=h: raise ValueError('Frozen source mismatch: '+p)
    x,y,names,cohort,original=development_data(); splits=nested_splits(y,cohort,cfg)
    df=pd.read_csv(run/'private/seed_oof.csv');validate_oof(df,y,cohort,splits,cfg)
    out.mkdir(); (out/'figures').mkdir()
    replay=[]; gates=[]; importance=[]; perturb=[]
    for fold,s in enumerate(splits):
        prep=joblib.load(run/f'checkpoints/preprocessor_f{fold}.joblib')
        if not np.array_equal(prep.fit_indices_,s['outer_train']): raise ValueError('Preprocessor fit scope changed')
        pair=prep.transform(x,s['outer_test'])
        for method in cfg['methods']:
            for seed in cfg['seeds'] if method in DEEP else [cfg['inner_seed']]:
                if method in DEEP:
                    ck=torch.load(run/f'checkpoints/{method}_f{fold}_s{seed}.pt',weights_only=False)
                    if ck['classes']!=['IDC','ILC'] or ck['train_rows']!=s['outer_train'].tolist() or ck['test_rows']!=s['outer_test'].tolist(): raise ValueError('Checkpoint class or scope mismatch')
                    m=GatedNetwork(ck['dims'],method,cfg,ck['candidate']).cuda();m.load_state_dict(ck['state']);p,g=predict(m,pair)
                else:
                    m=joblib.load(run/f'checkpoints/{method}_f{fold}.joblib'); p=classic_predict(m,pair)
                saved=df[(df.method==method)&(df.fold==fold)&(df.seed==seed)].set_index('development_row').loc[s['outer_test'],['p0','p1']].to_numpy()
                error=float(np.max(np.abs(p-saved)))
                if error>1e-7: raise ValueError('OOF/checkpoint disagreement')
                replay.append(dict(method=method,fold=fold,seed=seed,max_abs_error=error))
                if method=='gated':
                    for k,v in enumerate(m.views):
                        gates.append(dict(fold=fold,seed=seed,view=v,mean_weight=float(g[:,k].mean())))
                        pv={a:z.copy() for a,z in pair[0].items()}; pm={a:z.copy() for a,z in pair[1].items()};pv[v][:]=0;pm[v][:]=0
                        pp,_=predict(m,(pv,pm))
                        for j,r in enumerate(s['outer_test']): perturb.append(dict(view=v,seed=seed,row=int(r),p0=float(pp[j,0]),p1=float(pp[j,1])))
                    if seed==cfg['seeds'][0]:
                        values,masks=tensors(pair)
                        for v in values: values[v].requires_grad_(True)
                        logits,_,_=m(values,masks)
                        margin=logits[:,1]-logits[:,0]
                        grad=torch.autograd.grad(margin.sum(),list(values.values()))
                        for v,derivative in zip(values,grad):
                            if v=='mutation':
                                effects=[]
                                with torch.no_grad():
                                    for j in range(values[v].shape[1]):
                                        one={a:z.detach().clone() for a,z in values.items()};zero={a:z.detach().clone() for a,z in values.items()}
                                        one[v][:,j]=1;zero[v][:,j]=0
                                        a=m(one,masks)[0].softmax(1)[:,1];b=m(zero,masks)[0].softmax(1)[:,1]
                                        effects.append(float((a-b).abs().mean()))
                                scores=np.asarray(effects);kind='mean absolute P(ILC) difference setting mutation 0 versus 1'
                            else:
                                scores=(derivative*values[v]*masks[v]).abs().mean(0).detach().cpu().numpy();kind='absolute gradient-times-standardized-input, ILC-IDC logit margin'
                            order=np.argsort(-scores,kind='stable'); ranks=np.empty(len(scores),int);ranks[order]=np.arange(1,len(scores)+1)
                            for feature,score,rank in zip(prep.names_[v],scores,ranks): importance.append(dict(fold=fold,seed=seed,view=v,feature=str(feature),score=float(score),rank=int(rank),normalized_rank=float((rank-1)/max(1,len(scores)-1)),definition=kind))
                del m
        print(f'Replayed and interpreted fold {fold+1}/5',flush=True)
    pd.DataFrame(replay).to_csv(out/'replay.csv',index=False)
    result=[];ensemble={}; foldrows=[]; seedrows=[]
    for method in cfg['methods']:
        sub=df[df.method==method]; p=sub.groupby('development_row')[['p0','p1']].mean().reindex(range(len(y))).to_numpy(); ensemble[method]=p
        result.append(dict(method=method,label=LABELS[method],**metrics(y,p)))
        for fold,s in enumerate(splits): foldrows.append(dict(method=method,fold=fold,**metrics(y[s['outer_test']],p[s['outer_test']])))
        for seed,a in sub.groupby('seed'): seedrows.append(dict(method=method,seed=int(seed),**metrics(y,a.sort_values('development_row')[['p0','p1']].to_numpy())))
    summary=pd.DataFrame(result); summary.to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(foldrows).to_csv(out/'fold_metrics.csv',index=False);pd.DataFrame(seedrows).to_csv(out/'seed_metrics.csv',index=False)
    rng=np.random.default_rng(cfg['bootstrap_seed']); deltas={tuple(pair):[] for pair in cfg['primary_contrasts']}
    groups=[np.flatnonzero(y==c) for c in [0,1]]
    for b in range(cfg['bootstrap_repeats']):
        ids=np.concatenate([rng.choice(a,len(a),replace=True) for a in groups])
        vals={k:f1_score(y[ids],p[ids].argmax(1),average='macro') for k,p in ensemble.items() if any(k in c for c in deltas)}
        for (a,c),ls in deltas.items():ls.append(vals[a]-vals[c])
    paired=[];alpha=.05/len(deltas)
    for (a,b),ls in deltas.items():
        lo,hi=np.quantile(ls,[alpha/2,1-alpha/2]); paired.append(dict(candidate=a,reference=b,macro_f1_delta=metrics(y,ensemble[a])['macro_f1']-metrics(y,ensemble[b])['macro_f1'],simultaneous_ci_low=float(lo),simultaneous_ci_high=float(hi)))
    pd.DataFrame(paired).to_csv(out/'paired.csv',index=False)
    pd.DataFrame(gates).to_csv(out/'gates.csv',index=False)
    imp=pd.DataFrame(importance);imp.to_csv(out/'feature_attribution_by_fold.csv',index=False)
    agg=imp.groupby(['view','feature']).agg(appearing_folds=('fold','nunique'),mean_normalized_rank=('normalized_rank','mean'),mean_raw_score=('score','mean')).reset_index().sort_values(['view','mean_normalized_rank']);agg.to_csv(out/'feature_attribution.csv',index=False)
    perturb_df=pd.DataFrame(perturb);pr=[]
    for v,a in perturb_df.groupby('view'):
        p=a.groupby('row')[['p0','p1']].mean().reindex(range(len(y))).to_numpy();pr.append(dict(removed_view=v,**metrics(y,p)))
    pd.DataFrame(pr).to_csv(out/'modality_masking.csv',index=False)
    costs=pd.read_csv(run/'costs.csv');selected=json.loads((run/'inner_selection.json').read_text());complete=json.loads((run/'training_complete.json').read_text())
    cm=confusion_matrix(y,ensemble['gated'].argmax(1),labels=[0,1]);write(out/'confusion.json',cm.tolist())
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei'],'axes.unicode_minus':False,'figure.dpi':150,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(9,4.8)); ax.barh(summary.label[::-1],summary.macro_f1[::-1],color=['#7893B8' if m!='gated' else '#A62D3D' for m in summary.method[::-1]]);ax.set_xlim(0,1);ax.set_xlabel('Macro-F1（628 人 OOF）')
    for i,val in enumerate(summary.macro_f1[::-1]):ax.text(val+.01,i,f'{val:.4f}',va='center')
    fig.tight_layout();fig.savefig(out/'figures/benchmark.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5));fr=pd.DataFrame(foldrows)
    for i,m in enumerate(cfg['methods']):ax.scatter(np.full(5,i),fr[fr.method==m].macro_f1,s=28,color='#002E73')
    ax.set_xticks(range(len(cfg['methods'])),[LABELS[m] for m in cfg['methods']],rotation=25,ha='right');ax.set_ylabel('外层折 Macro-F1');fig.tight_layout();fig.savefig(out/'figures/fold_stability.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4)); hist=pd.read_csv(run/'logs/f0_gated_s2026_outer.csv');axes[0].plot(hist.updates,hist.train_eval_loss,label='训练集，eval 模式');axes[0].set_xlabel('更新步数');axes[0].set_ylabel('加权交叉熵');axes[0].legend()
    g=pd.DataFrame(gates).groupby('view').mean(numeric_only=True).reindex(VIEWS);axes[1].bar(['RNA','RPPA','突变'],g.mean_weight,color='#002E73');axes[1].set_ylim(0,1);axes[1].set_ylabel('门控平均权重（15 个外层模型）');fig.tight_layout();fig.savefig(out/'figures/training_and_gate.png');plt.close(fig)
    gs=summary[summary.method=='gated'].iloc[0]; gc=costs[costs.method=='gated']
    table=summary[['label','macro_f1','balanced_accuracy','ilc_precision','ilc_recall','ilc_f1','ilc_auprc','roc_auc','accuracy']].to_csv(index=False,float_format='%.4f')
    text=f'''# 三分支门控融合网络：课程汇报版实验报告

## 问题与数据
使用同一患者的 mRNA、RPPA 蛋白和非同义体细胞突变，预测临床病理 IDC/ILC 标签。原队列786人。本轮只使用628位开发患者（IDC511、ILC117），不重新评价历史158人。标签来自临床ONCOTREE字段，不是RNA计算的分型。由于此前OOF已被查看，本轮是迭代探索，不是全新独立确认。

## 模型为什么适合课堂讲解
每种组学输入由数值和观测掩码组成。训练内选择1024个RNA特征、最多256个常见突变基因及合格RPPA测量。每个分支经过128维隐藏层和32维表示层。三组32维表示共同产生三个softmax门控权重，按权重求和后由32→16→2分类头输出概率。LayerNorm、ReLU、dropout、类别加权交叉熵和AdamW用于训练。缺失值先归零再编码，掩码独立输入，整模态缺失时对应权重为零。突变零表示无对应公开非同义记录。RPPA不合并不同抗体或磷酸位点。

这是针对课程任务实现的常规门控神经融合网络，不宣称原创算法或Transformer。没有通路先验、SSL或预训练大模型，避免把解释负担转移到更多模块。

## 评价协议
5外层×3内层，外层种子2026/2027/2028。每个深度方法仅搜索2组优化配置，按内层Macro-F1选择；外层更新次数取相应内层最佳更新次数中位数。特征选择与标准化仅使用当前训练患者。三个传统基线使用相同输入政策和外层划分、各2组内层候选。单种子和概率集成分别保存；种子不是新增患者。外层结果在所有训练结束后才汇总。

## 真实结果
```csv
{table}```

门控模型参数量为{int(gc.parameters.min()):,}–{int(gc.parameters.max()):,}（全部可训练）。外层共训练60个神经网络和15个传统模型，全部重载回放。门控模型ILC混淆矩阵见confusion.json，顺序IDC/ILC。

比较门控与等权、RNA单分支、XGBoost的三个预声明差值见paired.csv。使用类别分层的患者级配对bootstrap，2000次，随机种子15112026，Bonferroni三项比较族。区间是条件于固定OOF的近似同时区间，不涵盖完整重训练或多轮开发的不确定性。不同方法各自选参，差值评价当前有限预算下的完整流程。

## 生物学解释
门控平均权重见gates.csv，仅表示模型内部行为。固定模型逐一遮蔽模态见modality_masking.csv，不等同于重新训练消融。RNA和RPPA使用绝对梯度×标准化输入；突变使用离散0/1翻转的平均概率差。两类分数不直接比较绝对尺度。特征表同时报告选入折数和折内标准化排名。归因分析预先指定seed2026的五个外层门控模型；没有声称完成跨种子归因稳定性。

CDH1/E-cadherin/CTNNB1可与既有TCGA小叶癌研究核对，但输入未选入、未被利用与生物学不重要不同。梯度、门控和输入扰动不能证明因果；极端突变翻转也可能偏离真实联合分布。本轮没有借用旧LR归因冒充神经模型解释，也没有重新进行通路发现。参考：https://doi.org/10.1016/j.cell.2015.09.033

## 成本与可复现性
全训练运行墙钟{complete['seconds']:.1f}秒（含内层选择、预处理、保存与回放）。门控15个外层模型优化阶段合计{gc.optimization_seconds.sum():.1f}秒，峰值PyTorch分配显存{gc.peak_allocated_mib.max():.1f}MiB。优化阶段计时含Python和评估开销，不是纯GPU算子时间。不得与包含内层搜索的总耗时直接排名。

复现入口：scripts/reproduce_course_gated.ps1；配置：configs/course_gated.json；环境沿用已有.venv-deep和requirements-deep-lock.txt，未重新安装。检查点、预处理器、逐患者OOF仅本地保存。每次使用新运行目录。report命令会重新核验标签、划分、依赖指纹及75个外层检查点；已存在报告目录时拒绝覆盖。

## 局限
样本量较小、类别不平衡、单TCGA队列、上游批次处理和患者交集选择均限制推广。ILC可能借助E-cadherin辅助诊断，标志物关联也可能与标签生成有关。模型门控采用加权和，可能丢失部分分支信息，评价只支持当前结构与搜索预算。没有以本轮成绩继续调整架构。历史实验全部保留。
'''
    (out/'实验报告.md').write_text(text,encoding='utf-8')
    write(out/'verification.json',dict(status='passed',models_replayed=len(replay),max_abs_probability_error=max(r['max_abs_error'] for r in replay),source_hashes_checked=True,true_labels_checked=True,patient_scopes_checked=True,report_source_sha256=digest(__file__),oof_sha256=digest(run/'private/seed_oof.csv')))
    print(summary.to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);generate(p.parse_args().run)
