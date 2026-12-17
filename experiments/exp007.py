"""EXP-007: matched-message distributed estimation; no LLM or physical field."""
import numpy as np
import pandas as pd

G, M, SEEDS = 8, 8, 512
N = G * M
BUDGET = 2 * (N - 1)
SCENARIOS = ('shared', 'weak_groups', 'strong_groups', 'wrong_groups', 'individual', 'outliers')
METHODS = ('isolated', 'ring_gossip', 'random_gossip', 'central_mean', 'flat_field', 'tree_mean', 'central_median', 'group_only', 'central_adaptive', 'hierarchical_field')


def estimate_groups(means):
    # Known independent observation noise variance=1; group size M is public.
    noise = 1 / M
    tau2 = max(0., np.var(means, ddof=1) - noise)
    weight = tau2 / (tau2 + noise)
    return means.mean() + weight * (means - means.mean()), weight


def environment(kind, rng):
    mu = rng.normal()
    tau = {'shared':0, 'weak_groups':.25, 'strong_groups':2, 'wrong_groups':2, 'individual':0, 'outliers':0}[kind]
    target = np.repeat(mu + tau * rng.normal(size=G), M)
    if kind == 'wrong_groups': target = rng.permutation(target)
    if kind == 'individual': target = mu + 3*rng.normal(size=N)
    obs = target + rng.normal(size=N)
    if kind == 'outliers': obs[rng.choice(N, 4, replace=False)] += 12
    return target, obs


def protocols(obs, rng):
    """One scalar per directed delivery, no free broadcast. Incidence counts sends + receives."""
    def ledger(): return np.zeros(N, dtype=int)
    def deliver(load, a, b, value):
        assert a != b
        load[a] += 1; load[b] += 1
        return float(value)
    def result(pred, load, weight=np.nan):
        messages = int(load.sum()//2)
        assert messages <= BUDGET and load.sum() == 2*messages
        return np.asarray(pred), messages, int(load.max()), weight
    outputs = {'isolated':result(obs.copy(),ledger())}
    for name in ('ring_gossip','random_gossip'):
        load=ledger(); v=obs.copy()
        edges = [(i,(i+1)%N) for i in rng.permutation(N)[:N-1]] if name=='ring_gossip' else [tuple(rng.choice(N,2,replace=False)) for _ in range(N-1)]
        for a,b in edges:
            ab=deliver(load,a,b,v[a]); ba=deliver(load,b,a,v[b]); v[a]=v[b]=(ab+ba)/2
        assert np.isclose(v.mean(),obs.mean())
        outputs[name]=result(v,load)
    # Star gather and individually charged return deliveries. Same input for all central rules.
    load=ledger(); gathered=obs.copy()
    for i in range(1,N): gathered[i]=deliver(load,i,0,obs[i])
    adaptive,w=estimate_groups(gathered.reshape(G,M).mean(axis=1))
    for name, pred, weight in [('central_mean',np.full(N,gathered.mean()),np.nan),('flat_field',np.full(N,gathered.mean()),np.nan),('central_median',np.full(N,np.median(gathered)),np.nan),('central_adaptive',np.repeat(adaptive,M),w)]:
        l=load.copy(); v=pred.copy()
        for i in range(1,N): v[i]=deliver(l,0,i,pred[i])
        outputs[name]=result(v,l,weight)
    # Balanced binary tree global reduction and broadcast, strong load baseline.
    l=ledger(); sums=obs.copy()
    for i in range(N-1,0,-1): sums[(i-1)//2]+=deliver(l,i,(i-1)//2,sums[i])
    v=np.empty(N); v[0]=sums[0]/N
    for i in range(1,N): v[i]=deliver(l,(i-1)//2,i,v[(i-1)//2])
    outputs['tree_mean']=result(v,l)
    # Within-group gather. Group leaders are predetermined; each handles M cells.
    l=ledger(); leaders=np.arange(0,N,M); means=[]
    for root in leaders:
        vals=[obs[root]]+[deliver(l,i,root,obs[i]) for i in range(root+1,root+M)]
        means.append(np.mean(vals))
    means=np.asarray(means)
    def scatter(l, values):
        v=np.empty(N)
        for root,value in zip(leaders,values):
            v[root]=value
            for i in range(root+1,root+M): v[i]=deliver(l,root,i,value)
        return v
    l_group=l.copy(); v_group=scatter(l_group,means)
    outputs['group_only']=result(v_group,l_group)
    # Shared field implemented as a two-tier aggregation, NOT free global memory.
    collected=means.copy()
    for j in range(1,G): collected[j]=deliver(l,leaders[j],0,means[j])
    values,w=estimate_groups(collected)
    for j in range(1,G): values[j]=deliver(l,0,leaders[j],values[j])
    v=scatter(l,values)
    outputs['hierarchical_field']=result(v,l,w)
    assert np.allclose(outputs['central_mean'][0],outputs['flat_field'][0])
    assert np.allclose(outputs['central_mean'][0],outputs['tree_mean'][0])
    assert np.allclose(outputs['central_adaptive'][0],v)
    assert all(outputs[k][1]==BUDGET for k in METHODS if k not in ('isolated','group_only'))
    return outputs


def run():
    rows=[]
    for kind in SCENARIOS:
        for seed in range(SEEDS):
            rng=np.random.default_rng(seed)
            target,obs=environment(kind,rng)
            for method,(pred,messages,peak,weight) in protocols(obs,rng).items():
                rows.append(dict(scenario=kind,seed=seed,method=method,mse=np.mean((pred-target)**2),messages=messages,peak_load=peak,local_weight=weight))
    df=pd.DataFrame(rows)
    assert len(df)==len(SCENARIOS)*SEEDS*len(METHODS)
    assert df.mse.ge(0).all() and df.messages.le(BUDGET).all()
    return df


def summarize(df):
    return df.groupby(['scenario','method'],sort=False)[['mse','messages','peak_load','local_weight']].mean().reset_index()


def paired(df):
    rng=np.random.default_rng(20261218)
    wide=df.pivot(index=['scenario','seed'],columns='method',values='mse')
    rows=[]
    for s in SCENARIOS:
        for baseline in ('central_mean','group_only','ring_gossip','central_adaptive','isolated','central_median'):
            d=(wide.loc[s,'hierarchical_field']-wide.loc[s,baseline]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(axis=1),[.025,.975])
            rows.append(dict(scenario=s,baseline=baseline,delta_mse=d.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from pathlib import Path
    import sys
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'/'exp007'
    out.mkdir(parents=True,exist_ok=True)
    df=run(); df.to_csv(out/'per_seed.csv',index=False)
    summarize(df).to_csv(out/'summary.csv',index=False); paired(df).to_csv(out/'paired.csv',index=False)
    print(summarize(df).pivot(index='method',columns='scenario',values='mse').round(4).to_string())
