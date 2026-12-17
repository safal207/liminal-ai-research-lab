"""EXP-010: online topology learning under a fixed peer-observation budget."""
import numpy as np
import pandas as pd

N, K, T, SEEDS = 32, 4, 480, 40
SCENARIOS = ('stable', 'recurring', 'fast', 'shared', 'individual', 'biased')
METHODS = ('isolated', 'fixed-random', 'random', 'random-weighted', 'frozen-learned', 'cumulative', 'discounted', 'discounted-weighted', 'dense-weighted', 'oracle-groups')


def environment(kind):
    rng = np.random.default_rng(2026121801)
    groups = np.stack([np.repeat(np.arange(4), 8)[rng.permutation(N)] for _ in range(2*SEEDS)]).reshape(2,SEEDS,N)
    labels = np.repeat(groups[0][None], T, axis=0)
    if kind == 'recurring': labels[160:320] = groups[1]
    if kind == 'fast':
        for t in range(0,T,40): labels[t:t+40] = groups[(t//40)%2]
    if kind == 'shared': labels[:] = 0
    if kind == 'individual': labels[:] = np.arange(N)
    latent = rng.normal(0,3,size=(T,SEEDS,N))
    target = np.take_along_axis(latent,labels,axis=2)
    obs = target+rng.normal(size=target.shape)
    if kind == 'biased': obs[:,:,0:4] += 8
    return labels,target,obs


def simulate(kind, method, labels, target, obs):
    rng = np.random.default_rng(2026121802)
    shape = (SEEDS,N,N)
    si = np.arange(SEEDS)[:,None,None]
    ni = np.arange(N)[None,:,None]
    diag = np.eye(N,dtype=bool)[None]
    distance = np.full(shape, 8.)
    count = np.zeros(shape,dtype=np.int32)
    fixed = None
    errors = np.empty((T,SEEDS))
    clean_errors = np.empty_like(errors)
    same = np.full_like(errors,np.nan)
    for t in range(T):
        x = obs[t]
        priorities = rng.random(shape)
        priorities = np.where(diag,2.,priorities)
        if method == 'isolated':
            pred = x
        else:
            if method == 'fixed-random':
                if fixed is None: fixed = np.argsort(priorities,axis=-1)[...,:K]
                peers = fixed
            elif method in ('random','random-weighted'):
                peers = np.argsort(priorities,axis=-1)[...,:K]
            elif method == 'oracle-groups':
                ranks = priorities + 3*(labels[t,:,:,None]!=labels[t,:,None,:]) + 10*diag
                peers = np.argsort(ranks,axis=-1)[...,:K]
            elif method == 'frozen-learned' and t >= 120:
                if fixed is None: fixed = np.argsort(np.where(diag,np.inf,distance),axis=-1)[...,:K]
                peers = fixed
            else:
                score = np.where(diag,np.inf,distance + priorities*1e-8)
                best = np.argsort(score,axis=-1)[...,:K-1]
                explore = priorities.copy(); explore[si,ni,best] = 2.
                peers = np.concatenate([best,explore.argmin(axis=-1)[...,None]],axis=-1)
            if t == 0:
                assert not np.any(peers == ni)
                assert np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
            peer_x = x[si,peers]
            if method in ('random-weighted','discounted-weighted','dense-weighted','oracle-groups'):
                # Discount dissimilar peers using past observations only.
                w = 1/(1+np.maximum(0,distance[si,ni,peers]-2))
                if method == 'oracle-groups': w = (labels[t][si,peers]==labels[t,:,:,None]).astype(float)
                pred = (x+(w*peer_x).sum(-1))/(1+w.sum(-1))
            else: pred = (x+peer_x.sum(-1))/(K+1)
            same[t] = (labels[t][si,peers]==labels[t,:,:,None]).mean(axis=(1,2))
            # Update after prediction; no latent target or future observations enter learner.
            if method == 'dense-weighted':
                distance += .15*((x[:,:,None]-x[:,None,:])**2-distance)
            elif method in ('random-weighted','cumulative','discounted','discounted-weighted') or (method=='frozen-learned' and t<120):
                old = distance[si,ni,peers]; count[si,ni,peers] += 1
                alpha = 1/(count[si,ni,peers]+2) if method in ('cumulative','frozen-learned') else .15
                distance[si,ni,peers] = old + alpha*((x[:,:,None]-peer_x)**2-old)
        err = (pred-target[t])**2
        errors[t] = err.mean(1)
        clean_errors[t] = err[:,4:].mean(1) if kind=='biased' else errors[t]
    messages = 0 if method=='isolated' else N*K
    # Dense learns from every peer, including those used for its prediction.
    if method=='dense-weighted': messages = N*(N-1)
    return errors,clean_errors,same,messages


def run():
    rows=[]; curves=[]
    for kind in SCENARIOS:
        labels,target,obs=environment(kind)
        for method in METHODS:
            err,clean,same,msg=simulate(kind,method,labels,target,obs)
            for seed in range(SEEDS):
                rows.append(dict(scenario=kind,method=method,seed=seed,mse=err[:,seed].mean(),clean_mse=clean[:,seed].mean(),late_mse=err[120:,seed].mean(),post_change_mse=err[160:200,seed].mean(),same_group=np.nan if method=='isolated' else same[:,seed].mean(),deliveries=msg))
            for t in range(T):
                curves.append(dict(scenario=kind,method=method,step=t,mse=err[t].mean(),same_group=np.nan if method=='isolated' else same[t].mean()))
    df=pd.DataFrame(rows); curve=pd.DataFrame(curves)
    assert len(df)==len(SCENARIOS)*len(METHODS)*SEEDS
    assert df.groupby(['scenario','method','seed']).size().eq(1).all()
    assert df.mse.ge(0).all()
    assert df[~df.method.isin(['isolated','dense-weighted'])].deliveries.eq(N*K).all()
    return df,curve


def summarize(df):
    return df.groupby(['scenario','method'],sort=False)[['mse','clean_mse','late_mse','post_change_mse','same_group','deliveries']].mean().reset_index()


def paired(df):
    rng=np.random.default_rng(1010); rows=[]
    for s in SCENARIOS:
        w=df[df.scenario==s].pivot(index='seed',columns='method',values='mse')
        for b in ('isolated','random-weighted','frozen-learned','cumulative','discounted','dense-weighted'):
            d=(w['discounted-weighted']-w[b]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
            rows.append(dict(scenario=s,baseline=b,delta_mse=d.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


def checks():
    labels,target,obs=environment('recurring')
    a=simulate('recurring','discounted-weighted',labels,target,obs)[0]
    changed=obs.copy(); changed[240:] += 100
    b=simulate('recurring','discounted-weighted',labels,target,changed)[0]
    assert np.array_equal(a[:240],b[:240]), 'future observations leak'
    # Change evaluation targets only, then reconcile using deterministic zero target and common input.
    z=np.zeros_like(target); z[240:]=100
    c=simulate('recurring','discounted-weighted',labels,z,obs)[0]
    d=simulate('recurring','discounted-weighted',labels,np.zeros_like(target),obs)[0]
    assert np.array_equal(c[:240],d[:240])
    print('PASS: future isolation, unique peers, no self-links; delivery and row checks in run()')


if __name__ == '__main__':
    from pathlib import Path
    out=Path(__file__).resolve().parent
    checks(); df,curve=run(); summary=summarize(df); comparison=paired(df)
    for name,table in [('per_seed',df),('curves',curve),('summary',summary),('paired',comparison)]: table.to_csv(out/f'{name}.csv',index=False)
    print(summary.pivot(index='method',columns='scenario',values='mse').round(4).to_string())
