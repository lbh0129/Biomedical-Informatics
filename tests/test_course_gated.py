import copy
import numpy as np
import pandas as pd
import pytest
import torch
from brca_fusion_course.experiment import GatedNetwork, metrics, validate_oof, train, predict
from brca_fusion_deep_v3.data import Preprocessor

def test_masks_and_gates():
    torch.manual_seed(12)
    dims={'mRNA':5,'RPPA':4,'mutation':3}
    m=GatedNetwork(dims,'gated',{'hidden':16,'embedding':8},{'dropout':0}).eval()
    x={v:torch.randn(7,d) for v,d in dims.items()}; masks={v:torch.ones_like(z) for v,z in x.items()}
    masks['RPPA'][0]=0
    for v in dims: masks[v][1]=0
    a,g,_=m(x,masks); changed=copy.deepcopy(x); changed['RPPA'][0]=999
    b,_,_=m(changed,masks)
    assert torch.equal(a,b) and torch.isfinite(a).all()
    assert g[0,1]==0 and g[1].sum()==0
    assert torch.allclose(g[2:].sum(1),torch.ones(5))

def test_train_only_preprocessing():
    rng=np.random.default_rng(4); y=np.array([0,1]*10)
    x={'mRNA':rng.normal(size=(20,15)),'RPPA':rng.normal(size=(20,6)),'mutation':rng.integers(0,2,(20,8)).astype(float)}
    names={v:np.array([str(i) for i in range(z.shape[1])]) for v,z in x.items()}
    cfg={'input_scheme':'supervised1024','mutation_features':8}
    p=Preprocessor(cfg).fit(x,names,np.arange(16),y)
    x['mRNA'][16:]=1e6
    q=Preprocessor(cfg).fit(x,names,np.arange(16),y)
    assert np.array_equal(p.mean_['mRNA'],q.mean_['mRNA'])
    assert set(p.fit_indices_)==set(range(16))

def fixture_oof():
    y=np.array([0,1,0,1]); cohort=pd.DataFrame({'PATIENT_ID':['a','b','c','d']})
    splits=[{'outer_test':np.array([0,1])},{'outer_test':np.array([2,3])}]
    d=pd.DataFrame(dict(method=['lr']*4,seed=[2026]*4,development_row=range(4),patient_id=cohort.PATIENT_ID,y=y,fold=[0,0,1,1],p0=[.8,.2,.7,.3],p1=[.2,.8,.3,.7]))
    return d,y,cohort,splits,{'methods':['lr'],'inner_seed':2026}

@pytest.mark.parametrize('kind',['label','patient','fold','duplicate','missing','method','seed','nan'])
def test_reject_bad_oof(kind):
    d,y,c,s,cfg=fixture_oof()
    if kind=='label': d.loc[0,'y']=1
    elif kind=='patient': d.loc[0,'patient_id']='d'
    elif kind=='fold': d.loc[0,'fold']=1
    elif kind=='duplicate': d=pd.concat([d,d.iloc[:1]])
    elif kind=='missing': d=d.iloc[:-1]
    elif kind=='method': d['method']='unknown'
    elif kind=='seed': d['seed']=0
    elif kind=='nan': d.loc[0,'p1']=np.nan
    with pytest.raises(ValueError): validate_oof(d,y,c,s,cfg)

def test_valid_oof():
    validate_oof(*fixture_oof())

def test_gpu_learns_and_reload(tmp_path):
    if not torch.cuda.is_available(): pytest.fail('Local acceptance requires GPU')
    rng=np.random.default_rng(8); y=np.array([0,1]*16)
    x={v:rng.normal(0,.2,(32,8)).astype('float32') for v in ['mRNA','RPPA','mutation']}
    x['mRNA'][:,0]=2*y-1
    pair=(x,{v:np.ones_like(a) for v,a in x.items()})
    cfg={'hidden':16,'embedding':8,'max_epochs':40,'patience':8}
    cand={'lr':.003,'weight_decay':0,'dropout':0,'batch_size':32}
    model,h,c=train({v:8 for v in x},'gated',cfg,cand,2026,pair,y,steps=120)
    p,_=predict(model,pair)
    assert metrics(y,p)['accuracy']>.95
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    for name in ['encoders','gate','head']:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in model.named_parameters() if n.startswith(name))
    f=tmp_path/'model.pt'; torch.save(model.state_dict(),f)
    other=GatedNetwork({v:8 for v in x},'gated',cfg,cand).cuda();other.load_state_dict(torch.load(f,weights_only=True))
    q,_=predict(other,pair)
    np.testing.assert_allclose(p,q,atol=1e-7,rtol=0)
