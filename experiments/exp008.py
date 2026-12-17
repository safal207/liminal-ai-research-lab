"""EXP-008: dependence-aware evidence aggregation under source copying and drift."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

SEEDS, TRAIN, TEST, G = 40, 1200, 1500, 8
EPS = .12
SCENARIOS = ('correlated', 'duplicates', 'corrupted', 'wrong_provenance', 'independent_shift', 'independent_matched')
METHODS = ('vote', 'naive_calibrated', 'family_vote', 'family_logistic', 'family_bayes', 'capped_bayes')


def generate(rng, n, p, kind):
    y = rng.integers(0, 2, n)
    sizes = np.full(G, 3)
    if kind in ('duplicates', 'corrupted', 'wrong_provenance'):
        sizes[0] = 33
    p = p.copy()
    if kind == 'corrupted':
        p[0] = .05
    if kind in ('independent_shift', 'independent_matched'):
        q = EPS + (1-2*EPS)*p
        correct = rng.binomial(sizes, q, size=(n,G))
    else:
        latent = rng.random((n,G)) < p
        correct = rng.binomial(sizes, np.where(latent, 1-EPS, EPS))
    counts = np.where(y[:,None]==1, correct, sizes-correct)
    if kind == 'wrong_provenance':
        # Random reassignment destroys the true lineage while retaining report counts.
        votes = np.concatenate([np.arange(k)[None,:] < counts[:,j,None] for j,k in enumerate(sizes)],axis=1)
        votes = np.take_along_axis(votes, rng.random(votes.shape).argsort(axis=1),axis=1)
        counts = np.stack([a.sum(axis=1) for a in np.split(votes,np.cumsum(sizes)[:-1],axis=1)],axis=1)
    return y, counts, sizes


def fit(y, k, m):
    c = np.where(y[:,None]==1,k,m-k)
    q = (c.sum(axis=0)+.5)/(len(y)*m+1)
    # Within-family pair disagreement identifies copy noise under the latent-source model.
    d = (2*c*(m-c)/(m*(m-1))).mean()
    e = np.clip((1-np.sqrt(max(0,1-2*d)))/2,.01,.49)
    p = np.clip((q-e)/(1-2*e),.02,.98)
    naive_score = ((2*k-m)*logit(q)).sum(axis=1)
    temp = LogisticRegression(C=100,fit_intercept=False).fit(naive_score[:,None],y)
    group = LogisticRegression(C=1).fit(2*k/m-1,y)
    return q,e,p,temp,group


def predictions(k,m,model):
    q,e,p,temp,group = model
    # Each source family contributes one latent evidence likelihood, not one per copy.
    a = k*np.log1p(-e)+(m-k)*np.log(e)
    b = k*np.log(e)+(m-k)*np.log1p(-e)
    lr = np.logaddexp(np.log(p)+a,np.log1p(-p)+b)-np.logaddexp(np.log1p(-p)+a,np.log(p)+b)
    naive_score = ((2*k-m)*logit(q)).sum(axis=1)
    return {
        'vote': (k.sum(axis=1)+.5)/(m.sum()+1),
        'naive_calibrated': temp.predict_proba(naive_score[:,None])[:,1],
        'family_vote': ((k/m).sum(axis=1)+.5)/(G+1),
        'family_logistic': group.predict_proba(2*k/m-1)[:,1],
        'family_bayes': expit(lr.sum(axis=1)),
        'capped_bayes': expit(np.clip(lr,-1.5,1.5).sum(axis=1)),
    }


def run():
    rows=[]
    for seed in range(SEEDS):
        rng=np.random.default_rng(seed)
        p=np.r_[.94,rng.uniform(.63,.85,G-1)]
        for s in SCENARIOS:
            # Same training sample for all correlated-training scenarios within a seed.
            tr=np.random.default_rng(10000+seed)
            te=np.random.default_rng(20000+seed)
            training_kind='independent_matched' if s=='independent_matched' else 'correlated'
            y,k,m=generate(tr,TRAIN,p,training_kind)
            model=fit(y,k,m)
            y,k,m=generate(te,TEST,p,s)
            preds=predictions(k,m,model)
            for method,prob in preds.items():
                prob=np.clip(prob,1e-10,1-1e-10)
                correct=(prob>=.5)==y
                confidence=np.maximum(prob,1-prob)
                rows.append(dict(scenario=s,seed=seed,method=method,accuracy=correct.mean(),logloss=-np.mean(y*np.log(prob)+(1-y)*np.log1p(-prob)),brier=np.mean((prob-y)**2),confident_wrong=np.mean((confidence>=.95)&~correct),reports=int(m.sum()),estimated_copy_noise=model[1]))
    df=pd.DataFrame(rows)
    assert len(df)==len(SCENARIOS)*SEEDS*len(METHODS)
    assert df.groupby(['scenario','seed','method']).size().eq(1).all()
    assert df.accuracy.between(0,1).all() and df.logloss.ge(0).all()
    return df


def summarize(df):
    return df.groupby(['scenario','method'],sort=False)[['accuracy','logloss','brier','confident_wrong','reports']].mean().reset_index()


def paired(df):
    rng=np.random.default_rng(888)
    rows=[]
    for s in SCENARIOS:
        for metric in ('accuracy','logloss'):
            w=df[df.scenario==s].pivot(index='seed',columns='method',values=metric)
            for a,b in [('family_bayes','naive_calibrated'),('family_bayes','family_logistic'),('capped_bayes','family_bayes')]:
                d=(w[a]-w[b]).to_numpy()
                lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(axis=1),[.025,.975])
                rows.append(dict(scenario=s,metric=metric,candidate=a,baseline=b,delta=d.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)


if __name__=='__main__':
    from pathlib import Path
    out=Path(__file__).resolve().parent
    df=run(); df.to_csv(out/'per_seed.csv',index=False)
    summarize(df).to_csv(out/'summary.csv',index=False); paired(df).to_csv(out/'paired.csv',index=False)
    print(summarize(df).round(4).to_string(index=False))
