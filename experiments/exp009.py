"""EXP-009: evolving evidence-fusion rules with sparse verification."""
import numpy as np
import pandas as pd
from itertools import product
from exp008 import generate, fit, predictions, METHODS as EXPERTS, G
SEEDS,T,TRAIN=32,1200,1200
BUDGETS=(.10,.25)
SCENARIOS={'stable':[('duplicates',1200)], 'recurring':[('duplicates',300),('corrupted',300)]*2,'fast':[('duplicates',50),('corrupted',50)]*12,'rare_corruption':[('duplicates',400),('corrupted',100),('duplicates',600),('corrupted',100)],'mixed':[(x,200) for x in ('correlated','duplicates','wrong_provenance','independent_shift','corrupted','duplicates')]}
# Genome: use observable report-count context, retention, fixed share.
GENOMES=np.array(list(product([0,1],[1.,.95,.80],[.03,.15])))
K,E=len(GENOMES),len(EXPERTS)
RET=GENOMES[:,1,None]; SHARE=GENOMES[:,2,None]; CONTEXT=GENOMES[:,0].astype(int)
adj=(np.sum(GENOMES[:,None,:]!=GENOMES[None,:,:],axis=2)==1).astype(float)
MUTATION=.95*np.eye(K)+.05*adj/adj.sum(axis=1,keepdims=True)
NAMES=(*EXPERTS,'equal-experts','hedge','fixed-share','context-share','uniform-genomes','selection-only','evolution','oracle-fixed')

def data(seed,scenario):
    rng=np.random.default_rng(seed); p=np.r_[.94,rng.uniform(.63,.85,G-1)]
    y,k,m=generate(np.random.default_rng(10000+seed),TRAIN,p,'correlated'); model=fit(y,k,m)
    ys,ps,cs,rs=[],[],[],[]; rng=np.random.default_rng(30000+seed)
    for kind,n in SCENARIOS[scenario]:
        y,k,m=generate(rng,n,p,kind); pred=predictions(k,m,model)
        ys.append(y); ps.append(np.column_stack([pred[e] for e in EXPERTS])); cs.append(np.full(n,int(m.sum()>24))); rs.extend([kind]*n)
    return np.concatenate(ys),np.clip(np.vstack(ps),1e-8,1-1e-8),np.concatenate(cs),np.array(rs)

def update(w,likelihood,retention=1.,share=0.):
    q=w**retention*likelihood; q=q/q.sum(axis=-1,keepdims=True)
    return (1-share)*q+share/E

def online(y,p,context,verified):
    states=np.full((K,2,E),1/E); hedge=np.full(E,1/E); fixed=hedge.copy(); ctx=np.tile(hedge,(2,1))
    pop=np.full(K,1/K); nomut=pop.copy(); idx=np.arange(K)
    output=np.empty((len(y),len(NAMES)-1)); trace=np.empty((len(y),3))
    for t,x in enumerate(p):
        c=context[t]; slots=CONTEXT*c; w=states[idx,slots]; gp=w@x
        output[t]=np.r_[x,x.mean(),hedge@x,fixed@x,ctx[c]@x,gp.mean(),nomut@gp,pop@gp]
        trace[t]=pop@GENOMES
        # All policies predict first; only the common verified schedule reveals labels.
        if verified[t]:
            target=y[t]; likelihood=x if target else 1-x; g_lik=gp if target else 1-gp
            hedge=update(hedge,likelihood); fixed=update(fixed,likelihood,share=.10); ctx[c]=update(ctx[c],likelihood,share=.10)
            states[idx,slots]=update(w,likelihood,RET,SHARE)
            nomut=nomut*g_lik; nomut/=nomut.sum(); pop=pop*g_lik; pop/=pop.sum(); pop=pop@MUTATION
    return output,trace

def metrics(y,p):
    p=np.clip(p,1e-8,1-1e-8); correct=(p>=.5)==y
    return float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))),float(correct.mean()),float(((np.maximum(p,1-p)>=.95)&~correct).mean())

def run():
    rows=[]; example=None
    for scenario in SCENARIOS:
        for seed in range(SEEDS):
            y,p,c,regime=data(seed,scenario); assert len(y)==T and p.shape==(T,E)
            order=np.random.default_rng(40000+seed).permutation(T); oracle=int(np.argmin([metrics(y,x)[0] for x in p.T]))
            for budget in BUDGETS:
                verified=np.zeros(T,dtype=bool); verified[order[:int(T*budget)]]=True
                out,trace=online(y,p,c,verified); pred=np.c_[out,p[:,oracle]]
                assert np.isfinite(pred).all() and (pred>0).all() and (pred<1).all()
                for j,name in enumerate(NAMES):
                    ll,acc,cw=metrics(y,pred[:,j]); mask=~verified; corrupt=(regime=='corrupted')
                    rows.append(dict(scenario=scenario,seed=seed,budget=budget,method=name,logloss=ll,accuracy=acc,confident_wrong=cw,high_confidence=float((np.maximum(pred[:,j],1-pred[:,j])>=.95).mean()),unverified_logloss=metrics(y[mask],pred[mask,j])[0],corrupted_logloss=metrics(y[corrupt],pred[corrupt,j])[0] if corrupt.any() else np.nan,verified=int(verified.sum())))
                if scenario=='recurring' and seed==0 and budget==.10: example=(y,pred,trace,regime,verified)
    df=pd.DataFrame(rows); assert len(df)==len(SCENARIOS)*SEEDS*len(BUDGETS)*len(NAMES)
    assert df.groupby(['scenario','seed','budget']).verified.nunique().eq(1).all()
    return df,example

def summarize(df):
    return df.groupby(['scenario','budget','method'],sort=False)[['logloss','accuracy','confident_wrong','high_confidence','unverified_logloss','corrupted_logloss','verified']].mean().reset_index()

def paired(df):
    rng=np.random.default_rng(909); rows=[]
    for s in SCENARIOS:
        for budget in BUDGETS:
            w=df[(df.scenario==s)&(df.budget==budget)].pivot(index='seed',columns='method',values='logloss')
            for b in ('family_bayes','family_vote','capped_bayes','hedge','fixed-share','context-share','uniform-genomes','selection-only','oracle-fixed'):
                d=(w.evolution-w[b]).to_numpy(); lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
                rows.append(dict(scenario=s,budget=budget,baseline=b,delta_logloss=d.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)

def checks():
    assert np.allclose(MUTATION.sum(1),1) and (MUTATION>=0).all()
    y,p,c,_=data(0,'recurring'); v=np.zeros(T,bool); v[::10]=True
    a,_=online(y,p,c,v); altered=y.copy(); altered[~v]=1-altered[~v]
    b,_=online(altered,p,c,v); assert np.array_equal(a,b), 'Unverified labels affected predictions'
    altered=y.copy(); altered[100:]=1-altered[100:]
    b,_=online(altered,p,c,v); assert np.array_equal(a[:101],b[:101]), 'Future or current label leakage'
    assert np.allclose(a[:,:E],p)
    print('PASS: mutation normalization, unverified-label isolation, predict-before-update, expert identity')

if __name__=='__main__':
    from pathlib import Path
    out=Path(__file__).resolve().parent
    checks(); df,_=run(); summary=summarize(df); comparison=paired(df)
    df.to_csv(out/'per_seed.csv',index=False); summary.to_csv(out/'summary.csv',index=False); comparison.to_csv(out/'paired.csv',index=False)
    print(summary[summary.budget==.10].pivot(index='method',columns='scenario',values='logloss').round(4).to_string())
