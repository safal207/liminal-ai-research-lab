"""EXP-005: adaptive hierarchical memory vs flat and strong tree baselines."""
import numpy as np
import pandas as pd
from scipy.special import betaln

from sklearn.tree import DecisionTreeClassifier

D = 8
N = 2 ** D
SEEDS = 40
SCENARIOS = ('coarse', 'multiscale', 'shuffled', 'parity')
METHODS = ('global', 'flat', 'fixed-depth', 'adaptive-pruned', 'tree-mixture', 'CART', 'validated-router')


def environment(kind, rng):
    p = np.repeat(rng.choice([.12, .88], 8), 32)
    if kind in ('multiscale', 'shuffled'):
        for g in rng.choice(8, 4, replace=False):
            p[g*32:(g+1)*32] = np.repeat(rng.choice([.08, .92], 8), 4)
    if kind == 'shuffled':
        p = rng.permutation(p)
    if kind == 'parity':
        p = np.array([.88 if i.bit_count() % 2 else .12 for i in range(N)])
    return p


def sample(rng, pool, p, n):
    x = rng.choice(pool, n)
    y = (rng.random(n) < p[x]).astype(int)
    return x, y


def bits(x):
    return (np.asarray(x)[:, None] >> np.arange(D-1, -1, -1)) & 1


def loss(y, p):
    p = np.clip(p, 1e-8, 1-1e-8)
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)))


def fit_prefix(x, y):
    count = np.zeros(2*N, dtype=int)
    ones = count.copy()
    count[N:] = np.bincount(x, minlength=N)
    ones[N:] = np.bincount(x, weights=y, minlength=N).astype(int)
    for i in range(N-1, 0, -1):
        count[i] = count[2*i]+count[2*i+1]
        ones[i] = ones[2*i]+ones[2*i+1]
    mean = (ones+.5)/(count+1)
    ll = betaln(ones+.5, count-ones+.5)-betaln(.5,.5)
    best, mix = ll.copy(), ll.copy()
    split = np.zeros(2*N, dtype=bool)
    w = np.zeros(2*N)
    for i in range(N-1, 0, -1):
        a, b = ll[i]-np.log(2), best[2*i]+best[2*i+1]-np.log(2)
        split[i] = b > a
        best[i] = max(a,b)
        a, b = ll[i]-np.log(2), mix[2*i]+mix[2*i+1]-np.log(2)
        mix[i] = np.logaddexp(a,b)
        w[i] = np.exp(b-mix[i])
    hard, soft = np.zeros(N), np.zeros(N)
    leaves = set()
    for j in range(N):
        i = 1
        while i < N and split[i]:
            i = 2*i+((j >> (D-i.bit_length())) & 1)
        hard[j] = mean[i]
        leaves.add(i)
        i, v = N+j, mean[N+j]
        while i > 1:
            i //= 2
            v = (1-w[i])*mean[i]+w[i]*v
        soft[j] = v
    fixed = []
    for depth in range(D+1):
        nodes = (1 << depth) + (np.arange(N) >> (D-depth))
        pred = mean[nodes].copy()
        pred[count[nodes]==0] = mean[1]
        fixed.append(pred)
    return fixed, hard, soft, len(leaves), int(np.count_nonzero(count))


def run():
    rows = []
    for kind in SCENARIOS:
        for seed in range(SEEDS):
            rng = np.random.default_rng(seed)
            p = environment(kind, rng)
            order = rng.permutation(N)
            train, val, test = order[:154], order[154:205], order[205:]
            x,y = sample(rng, train,p,2048)
            xv1,yv1 = sample(rng,train,p,512)
            xv2,yv2 = sample(rng,val,p,512)
            xv,yv = np.r_[xv1,xv2],np.r_[yv1,yv2]
            xs,ys = sample(rng,train,p,2048)
            xu,yu = sample(rng,test,p,2048)
            assert not set(x).intersection(xu)
            fixed,hard,soft,k,n_nodes = fit_prefix(x,y)
            depth = min(range(D+1),key=lambda d:loss(yv,fixed[d][xv]))
            candidates = []
            for kcart in (2,4,8,16,32,64,128,256):
                tree = DecisionTreeClassifier(max_leaf_nodes=kcart,min_samples_leaf=4,random_state=seed)
                tree.fit(bits(x),y)
                # Jeffreys smoothing on leaf probability for fair log loss.
                leaf = tree.apply(bits(x)); nodes = tree.tree_.node_count
                ct = np.bincount(leaf,minlength=nodes); sy = np.bincount(leaf,weights=y,minlength=nodes)
                pr = (sy+.5)/(ct+1)
                candidates.append((loss(yv,pr[tree.apply(bits(xv))]),pr[tree.apply(bits(np.arange(N)))],tree.get_n_leaves(),nodes))
            _,cart,kcart,ncart = min(candidates,key=lambda t:t[0])
            configs = [(fixed[0],1,1),(fixed[D],N,N),(fixed[depth],2**depth,2**depth),(hard,k,2*k-1),(soft,2*N-1,2*N-1),(cart,kcart,ncart)]
            chosen = min(range(len(configs)),key=lambda i:loss(yv,configs[i][0][xv]))
            configs.append(configs[chosen])
            for name,(pred,params,nodes) in zip(METHODS,configs):
                assert np.all((pred>0)&(pred<1))
                z=np.r_[ys,yu]; q=pred[np.r_[xs,xu]]
                rows.append(dict(scenario=kind,seed=seed,method=name,logloss=loss(z,q),unseen_logloss=loss(yu,pred[xu]),accuracy=np.mean((q>=.5)==z),parameters=params,nodes=nodes,selected=METHODS[chosen] if name=='validated-router' else name))
    df=pd.DataFrame(rows)
    assert len(df)==len(SCENARIOS)*SEEDS*len(METHODS)
    return df


def summarize(df):
    return df.groupby(['scenario','method'],sort=False)[['logloss','unseen_logloss','accuracy','parameters','nodes']].mean().reset_index()


if __name__ == '__main__':
    from pathlib import Path
    out=Path(__file__).resolve().parents[1]/'results'/'exp005'
    out.mkdir(parents=True,exist_ok=True)
    df=run(); summary=summarize(df)
    df.to_csv(out/'per_seed.csv',index=False); summary.to_csv(out/'summary.csv',index=False)
    print(summary.round(4).to_string(index=False))
