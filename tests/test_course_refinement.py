import copy
import numpy as np
import pandas as pd
import pytest
import torch
from brca_fusion_course.refinement import ConcatNetwork, train, validate
from brca_fusion_course import experiment as b

def model(method='concat',drop=0.):
    return ConcatNetwork({v:5 for v in b.VIEWS},method,dict(hidden=16,embedding=8,modality_dropout=drop),dict(dropout=0.))

def pair(n=12):
    x={v:torch.randn(n,5) for v in b.VIEWS}
    return x,{v:torch.ones_like(a) for v,a in x.items()}

def test_full_representation_keeps_three_branches():
    m=model().eval();x,mask=pair();p,keep,z=m(x,mask)
    assert z.shape==(12,24) and p.shape==(12,2)
    z.sum().backward()
    for v in b.VIEWS:assert m.encoders[v][0].weight.grad.abs().sum()>0

def test_mask_and_all_missing_safe():
    m=model().eval();x,mask=pair()
    for v in b.VIEWS:mask[v][0]=0
    mask['RPPA'][1]=0
    p,_,z=m(x,mask);xx=copy.deepcopy(x);xx['RPPA'][1]=1e6
    q,_,_=m(xx,mask)
    assert torch.equal(p,q) and torch.isfinite(p).all() and z[0].abs().sum()==0

def test_modality_dropout_never_removes_last_observed():
    m=model('concat_dropout',1).train();x,mask=pair(500)
    mask['RPPA'][0]=0;mask['mutation'][0]=0
    for v in b.VIEWS:mask[v][1]=0
    _,keep,_=m(x,mask)
    assert keep[0].sum()==1 and keep[1].sum()==0
    assert (keep[2:].sum(1)==2).all()

def test_dropout_off_in_evaluation():
    m=model('concat_dropout',1).eval();x,mask=pair()
    a,k,_=m(x,mask);q,l,_=m(x,mask)
    assert torch.equal(a,q) and k.sum()==36 and torch.equal(k,l)

def test_dropout_rate_and_symmetry():
    torch.manual_seed(5);m=model('concat_dropout',.2).train();x,mask=pair(20000)
    _,keep,_=m(x,mask)
    assert .18 < float((keep.sum(1)==2).float().mean()) < .22
    assert torch.all((1-keep).mean(0)>.05) and torch.all((1-keep).mean(0)<.085)

def test_gpu_fit_reload(tmp_path):
    if not torch.cuda.is_available():pytest.fail('GPU acceptance required')
    rng=np.random.default_rng(9);y=np.array([0,1]*16)
    x={v:rng.normal(0,.2,(32,5)).astype('float32') for v in b.VIEWS};x['RPPA'][:,0]=2*y-1
    p=(x,{v:np.ones_like(a) for v,a in x.items()})
    cfg=dict(hidden=16,embedding=8,max_epochs=40,patience=8,modality_dropout=.2)
    cand=dict(lr=.003,weight_decay=0,dropout=0,batch_size=32)
    m,_,_=train({v:5 for v in b.VIEWS},'concat',cfg,cand,2026,p,y,steps=100)
    pred,_=b.predict(m,p);assert b.metrics(y,pred)['accuracy']>.95
    path=tmp_path/'m.pt';torch.save(m.state_dict(),path)
    q=ConcatNetwork({v:5 for v in b.VIEWS},'concat',cfg,cand).cuda();q.load_state_dict(torch.load(path,weights_only=True))
    np.testing.assert_allclose(pred,b.predict(q,p)[0],atol=1e-7,rtol=0)

@pytest.mark.parametrize('kind',['label','patient','fold','duplicate','missing','method','seed','nan','inf','range','sum'])
def test_reject_corruption(kind):
    y=np.array([0,1,0,1]);c=pd.DataFrame({'PATIENT_ID':['a','b','c','d']});s=[{'outer_test':[0,1]},{'outer_test':[2,3]}]
    d=pd.DataFrame(dict(method=['concat']*4,seed=[2026]*4,development_row=range(4),patient_id=c.PATIENT_ID,y=y,fold=[0,0,1,1],p0=[.8,.2,.8,.2],p1=[.2,.8,.2,.8]))
    if kind=='label':d.loc[0,'y']=1
    elif kind=='patient':d.loc[0,'patient_id']='d'
    elif kind=='fold':d.loc[0,'fold']=1
    elif kind=='duplicate':d=pd.concat([d,d.iloc[:1]])
    elif kind=='missing':d=d.iloc[:-1]
    elif kind=='method':d['method']='bad'
    elif kind=='seed':d['seed']=1
    elif kind=='nan':d.loc[0,'p1']=np.nan
    elif kind=='inf':d.loc[0,'p1']=np.inf
    elif kind=='range':d.loc[0,'p1']=1.5
    elif kind=='sum':d.loc[0,'p0']=.3
    with pytest.raises(ValueError):validate(d,y,c,s,dict(methods=['concat'],seeds=[2026]))

def test_feature_table_preserves_column_named_view():
    from brca_fusion_course.refinement_report import feature_rows,md_table
    df=pd.DataFrame([dict(view='RPPA',feature='CDH1|E-Cadherin',appearing_folds=5,mean_normalized_rank=.01,mean_raw_score=.12)])
    rows=feature_rows(df)
    assert rows[0][0]=='RPPA' and rows[0][1]=='CDH1 / E-Cadherin'
    assert 'bound method' not in md_table(['view','feature','folds','rank','effect'],rows)

@pytest.mark.parametrize('field',['classes','method','seed','fold','train_rows','test_rows'])
def test_checkpoint_identity_rejects_corruption(field):
    from brca_fusion_course.refinement_report import verify_ck
    ck=dict(classes=['IDC','ILC'],method='concat',seed=2026,fold=0,train_rows=[0,1],test_rows=[2,3])
    s={'outer_train':np.array([0,1]),'outer_test':np.array([2,3])}
    verify_ck(ck,'concat',2026,0,s)
    ck[field]=[] if isinstance(ck[field],list) else 'bad'
    with pytest.raises(ValueError):verify_ck(ck,'concat',2026,0,s)

def test_validation_survives_optimized_python():
    import subprocess,sys
    script="""
import numpy as np,pandas as pd
from brca_fusion_course.refinement import validate
from brca_fusion_course.refinement_report import verify_ck
y=np.array([0,1]);c=pd.DataFrame({'PATIENT_ID':['a','b']})
s=[{'outer_test':np.array([0,1])}]
d=pd.DataFrame(dict(method=['concat']*2,seed=[2026]*2,development_row=[0,1],patient_id=['a','b'],y=[1,1],fold=[0,0],p0=[.8,.2],p1=[.2,.8]))
try:validate(d,y,c,s,dict(methods=['concat'],seeds=[2026]))
except ValueError:pass
else:raise RuntimeError('Wrong labels accepted under -O')
ck=dict(classes=['ILC','IDC'],method='concat',seed=2026,fold=0,train_rows=[0],test_rows=[1])
try:verify_ck(ck,'concat',2026,0,dict(outer_train=np.array([0]),outer_test=np.array([1])))
except ValueError:pass
else:raise RuntimeError('Wrong class order accepted under -O')
print('Optimized-Python rejection passed')
"""
    result=subprocess.run([sys.executable,'-O','-c',script],capture_output=True,text=True,check=True)
    assert 'Optimized-Python rejection passed' in result.stdout
