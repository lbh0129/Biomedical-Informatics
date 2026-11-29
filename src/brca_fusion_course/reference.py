"""Create a baseline checkpoint manifest after an actual, read-only replay.

Needed only when recreating the preceding course experiment from prepared data.
An existing checksum file is validated, never overwritten.
"""
from pathlib import Path
import argparse,json
import joblib,numpy as np,pandas as pd,torch
from . import experiment as b
from .refinement_report import verify_ck,replay_error

def seal(run):
    run=Path(run);target=run/'acceptance/checkpoint_checksums.json'
    protocol=json.loads((run/'frozen_protocol.json').read_text(encoding='utf-8'));cfg=protocol['config']
    for p,h in protocol['source_hashes'].items():
        if b.digest(p)!=h:raise ValueError('Baseline frozen source mismatch')
    if target.exists():
        for name,h in json.loads(target.read_text(encoding='utf-8')).items():
            if b.digest(run/'checkpoints'/name)!=h:raise ValueError('Existing baseline checksum mismatch')
        print('Existing baseline checkpoint manifest verified.');return
    if not (run/'training_complete.json').exists():raise ValueError('Baseline training incomplete')
    x,y,names,cohort,_=b.development_data();splits=b.nested_splits(y,cohort,cfg)
    df=pd.read_csv(run/'private/seed_oof.csv');b.validate_oof(df,y,cohort,splits,cfg);replay=[]
    for fold,s in enumerate(splits):
        prep=joblib.load(run/f'checkpoints/preprocessor_f{fold}.joblib')
        if not np.array_equal(prep.fit_indices_,s['outer_train']):raise ValueError('Fit scope mismatch')
        pair=prep.transform(x,s['outer_test'])
        for method in cfg['methods']:
            for seed in cfg['seeds'] if method in b.DEEP else [cfg['inner_seed']]:
                if method in b.DEEP:
                    ck=torch.load(run/f'checkpoints/{method}_f{fold}_s{seed}.pt',weights_only=False);verify_ck(ck,method,seed,fold,s)
                    m=b.GatedNetwork(ck['dims'],method,cfg,ck['candidate']).cuda();m.load_state_dict(ck['state']);p,_=b.predict(m,pair)
                else:
                    m=joblib.load(run/f'checkpoints/{method}_f{fold}.joblib');p=b.classic_predict(m,pair)
                replay.append(replay_error(df,method,fold,seed,s['outer_test'],p));del m
    target.parent.mkdir(exist_ok=True)
    b.write(target,{p.name:b.digest(p) for p in sorted((run/'checkpoints').iterdir()) if p.is_file()})
    b.write(target.parent/'baseline_manifest_replay.json',dict(status='passed',models_replayed=len(replay),max_abs_error=max(z['max_abs_error'] for z in replay),source_sha256=b.digest(__file__)))
    print(f'Baseline manifest created after replaying {len(replay)} models.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);seal(p.parse_args().run)
