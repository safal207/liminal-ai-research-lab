"""EXP-006: budgeted detail acquisition, with and without disagreement features."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits, load_wine
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = 12
BUDGETS = (.10, .25, .50)
TASKS = ('digits', 'wine', 'noise-control')
POLICIES = ('random', 'entropy', 'margin', 'disagreement', 'gain-basic', 'gain-mirror')


def data(task, seed):
    if task == 'digits':
        x, y = load_digits(return_X_y=True)
        cheap = x.reshape(-1,4,2,4,2).mean(axis=(2,4)).reshape(-1,16)
    elif task == 'wine':
        x, y = load_wine(return_X_y=True)
        cheap = x[:, :4]
    else:
        rng = np.random.default_rng(1000+seed)
        cheap = rng.normal(size=(1800, 4))
        y = (cheap[:,0] + .6*cheap[:,1] + rng.normal(size=len(cheap)) > 0).astype(int)
        x = np.c_[cheap, rng.normal(size=(len(y), 12))]
    return cheap, x, y


def fit_pair(x, y, seed):
    a = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    b = ExtraTreesClassifier(n_estimators=60,min_samples_leaf=2,random_state=seed,n_jobs=1)
    return a.fit(x,y), b.fit(x,y)


def entropy(p):
    return -(p*np.log(np.clip(p,1e-12,1))).sum(axis=1)


def features(models, x):
    a,b = [m.predict_proba(x) for m in models]
    p = (a+b)/2
    ordered = np.sort(p,axis=1)
    h = entropy(p)
    margin = 1-(ordered[:,-1]-ordered[:,-2])
    js = np.maximum(0,h-(entropy(a)+entropy(b))/2)
    disagree = (a.argmax(1)!=b.argmax(1)).astype(float)
    base = np.c_[p,h,margin]
    mirror = np.c_[base,js,disagree,entropy(a),entropy(b),np.abs(a-b).max(1)]
    return p,base,mirror,h,margin,js


def run():
    rows=[]
    for task in TASKS:
        for seed in range(SEEDS):
            c,x,y=data(task,seed)
            ids=np.arange(len(y))
            tr,tmp=train_test_split(ids,test_size=.4,stratify=y,random_state=seed)
            va,te=train_test_split(tmp,test_size=.5,stratify=y[tmp],random_state=seed+100)
            assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
            cheap=fit_pair(c[tr],y[tr],seed)
            full=fit_pair(x[tr],y[tr],seed)
            pv,bv,mv,*_=features(cheap,c[va]); fv=features(full,x[va])[0]
            pt,bt,mt,h,margin,js=features(cheap,c[te]); ft=features(full,x[te])[0]
            cv=(pv.argmax(1)==y[va]); dv=(fv.argmax(1)==y[va]); target=dv.astype(float)-cv.astype(float)
            basic=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(bv,target)
            mirror=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(mv,target)
            rng=np.random.default_rng(seed+200)
            scores=[rng.random(len(te)),h,margin,js,basic.predict(bt),mirror.predict(mt)]
            ct=pt.argmax(1)==y[te]; dt=ft.argmax(1)==y[te]
            for name,acc,frac in [('cheap-only',ct.mean(),0),('full-only',dt.mean(),1)]:
                rows.append(dict(task=task,seed=seed,policy=name,budget=frac,accuracy=acc,acquired=frac,n_test=len(te)))
            for budget in BUDGETS:
                k=int(np.floor(budget*len(te)))
                for name,score in zip(POLICIES,scores):
                    # Stable, label-free ranking; exactly the same acquisition count.
                    chosen=np.argsort(-score,kind='stable')[:k]
                    result=ct.copy(); result[chosen]=dt[chosen]
                    assert len(chosen)==len(set(chosen))==k
                    rows.append(dict(task=task,seed=seed,policy=name,budget=budget,accuracy=result.mean(),acquired=k/len(te),n_test=len(te)))
                # Label-aware upper bound, not a deployable policy.
                upper=ct.mean()+min(k,np.sum(~ct & dt))/len(te)
                rows.append(dict(task=task,seed=seed,policy='oracle-upper',budget=budget,accuracy=upper,acquired=k/len(te),n_test=len(te)))
    df=pd.DataFrame(rows)
    assert len(df)==len(TASKS)*SEEDS*(2+len(BUDGETS)*(len(POLICIES)+1))
    assert df.accuracy.between(0,1).all()
    return df


def summarize(df):
    return df.groupby(['task','budget','policy'],sort=False)[['accuracy','acquired','n_test']].mean().reset_index()


if __name__ == '__main__':
    from pathlib import Path
    out=Path(__file__).resolve().parents[1]/'results'/'exp006'; out.mkdir(parents=True,exist_ok=True)
    df=run(); df.to_csv(out/'per_seed.csv',index=False); summarize(df).to_csv(out/'summary.csv',index=False)
    print(summarize(df).query('budget == 0.25 or budget == 0 or budget == 1').round(4).to_string(index=False))
