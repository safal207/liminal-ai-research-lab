"""Fresh test of the two training interventions. No teaching bias or traces."""
from concurrent.futures import ProcessPoolExecutor
import argparse, numpy as np,pandas as pd, json
from experiments.train014 import OUT,digest
from experiments import exp013 as old,edges014 as ed,tiny014 as tiny
from experiments.plastic014 import VARIANTS,SEEDS

def run_scenario(s):
    y,x,rep,v=ed.episode(s,143,16)
    assert np.all(v.sum(0)==48)
    X=ed.stream(x,rep)[2].reshape(-1,5,10)
    X[...,8:]=0
    assert (X[...,8:]==0).all()
    rows=[]
    raw=(x-y)**2
    raw_loss=raw.mean((0,2)); raw_post=raw[240:].mean((0,2))
    with np.load(OUT/'plastic_weights.npz',allow_pickle=False) as archive:
        for seed in SEEDS:
            for variant in VARIANTS:
                p={k:archive[f'{variant}_{seed}_{k}'] for k in tiny.init(seed)}
                e=(x+tiny.infer(X,p).reshape(x.shape)-y)**2
                mse=e.mean((0,2))
                post=e[240:].mean((0,2))
                shock=e[240:256].mean((0,2))
                hidden=(e*(~v)).sum((0,2))/(432*32)
                for i in range(len(mse)):
                    rows.append(dict(scenario=s,variant=variant,init=seed,seed=i,
                                     mse=mse[i],raw=raw_loss[i],post=post[i],raw_post=raw_post[i],
                                     shock16=shock[i],unverified=hidden[i]))
    print('Tested',s,len(rows),flush=True)
    return rows

def analyse(df):
    assert len(df)==14*4*6*16 and not df.duplicated(['scenario','variant','init','seed']).any()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    summary=df.groupby(['scenario','variant']).mean(numeric_only=True).drop(columns=['seed','init'])
    summary.to_csv(OUT/'plastic_summary.csv')
    by_init=df.groupby(['scenario','variant','init'])[['mse','raw']].mean()
    by_init['ratio']=by_init.mse/by_init.raw
    per=by_init.ratio.unstack(['variant','init']).loc[list(old.SCENARIOS)].mean().unstack(0)
    per.to_csv(OUT/'plastic_init.csv')
    print(per.round(6).to_string())
    print(summary.mse.unstack().round(5).to_string())
    s=summary.loc['shared_to_individual']
    ind=summary.loc['individual']
    print('Safety',pd.DataFrame(dict(individual=ind.mse/ind.raw,post=s.post/s.raw_post,early=s.shock16)))
    draws=6000; rng=np.random.default_rng(14017)
    # Pair all methods. Resample initializations globally and episodes separately per task.
    a=rng.integers(6,size=(draws,6))
    b=rng.integers(16,size=(draws,12,16))
    af=np.eye(6)[a].mean(1); bf=np.eye(16)[b].mean(2)
    raw=df.groupby(['scenario','seed']).raw.mean().unstack().loc[list(old.SCENARIOS)].to_numpy()
    den=np.einsum('brs,rs->br',bf,raw)
    boots={}
    macro=per.mean()
    for method in VARIANTS:
        x=df[df.variant==method].pivot(index='scenario',columns=['init','seed'],values='mse')
        x=x.loc[list(old.SCENARIOS)].sort_index(axis=1).to_numpy().reshape(12,6,16)
        model=np.einsum('bi,ris->brs',af,x)
        boots[method]=(np.einsum('brs,brs->br',bf,model)/den).mean(1)
    records=[]
    for method in VARIANTS:
        change=100*(boots[method]/boots['base']-1)
        low,high=np.quantile(change,[.05/6,1-.05/6])
        records.append(dict(variant=method,macro=macro[method],
            relative_pct=100*(macro[method]/macro.base-1),low=low,high=high,
            fit_wins=int((per[method]<per.base).sum()),
            scenario_wins=int((summary.mse.unstack().loc[list(old.SCENARIOS),method]
                              <summary.mse.unstack().loc[list(old.SCENARIOS),'base']).sum()),
            individual_raw=ind.loc[method,'mse']/ind.loc[method,'raw'],
            post_raw=s.loc[method,'post']/s.loc[method,'raw_post']))
    stats=pd.DataFrame(records)
    stats.to_csv(OUT/'plastic_contrasts.csv',index=False)
    print(stats.round(6).to_string(index=False))
    def interaction(x):return x['joint']-x['plastic']-x['guide']+x['base']
    print('Interaction',interaction(macro),np.quantile(interaction(boots),[.025,.975]))
    print('PASS',len(df),'rows, standard inference, coefficient channels zero, no training-time signals.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    lock=json.loads((OUT/'plastic_lock.json').read_text())
    assert all(digest(key)==v for key,v in lock.items())
    path='experiments/test_plastic014.py'
    (OUT/'plastic_test_sha256.txt').write_bytes((digest(path)+'  '+path+'\n').encode())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=[row for run in pool.map(run_scenario,old.SCENARIOS+('offset12','noise2')) for row in run]
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'plastic_seeds.csv',index=False)
    analyse(df)
