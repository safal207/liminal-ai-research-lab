"""LIMINAL CORE 0.1: exploratory online integration, not an LLM.
Run: python experiments/exp011.py --out results/exp011
Requires numpy, pandas, matplotlib. All data synthetic.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

N,K,T,S = 32,4,480,40
SCENARIOS=('stable','recurring','fast','shared','individual','biased',
           'persistent','persistent_switch','copied','wrong_provenance')
METHODS=('raw','local_ema','graph','provenance_graph','fixed_mix',
         'adaptive_local','adaptive_graph','adaptive_duplicate','core_global','core_context')
ADAPTIVE=METHODS[5:]
GRAPH_METHODS=METHODS[2:5]+METHODS[6:]
# Fixed exploratory protocol: no test-scenario hyperparameter selection.
ALPHA=.5
DIST_ALPHA=.15
RISK_ALPHA=.15
RISK_FLOOR=.15
CONTEXT_THRESHOLD=3.

def environment(kind):
    rng=np.random.default_rng(2026121801)
    groups=np.stack([np.repeat(np.arange(4),8)[rng.permutation(N)] for _ in range(2*S)]).reshape(2,S,N)
    labels=np.repeat(groups[0][None],T,axis=0)
    if kind in ('recurring','persistent_switch'): labels[160:320]=groups[1]
    if kind=='fast':
        for t in range(0,T,40): labels[t:t+40]=groups[t//40%2]
    if kind in ('shared','copied','wrong_provenance'): labels[:]=0
    if kind=='individual': labels[:]=np.arange(N)
    latent=rng.normal(0,3,size=(T,S,N))
    if kind in ('persistent','persistent_switch'):
        rho=.95
        for t in range(1,T): latent[t]=rho*latent[t-1]+np.sqrt(1-rho*rho)*latent[t]
    y=np.take_along_axis(latent,labels,axis=2)
    e=rng.normal(size=y.shape)
    reported=np.broadcast_to(np.arange(N),(S,N)).copy()
    if kind in ('copied','wrong_provenance'):
        # Eight independent noise families; blocks of four nodes share their noise.
        true_family=np.broadcast_to(np.arange(N)//4,(S,N))
        e=np.take_along_axis(e,true_family[None],axis=2)
        reported=true_family.copy()
        if kind=='wrong_provenance':
            reported=np.stack([rng.permutation(row) for row in reported])
    x=y+e
    if kind=='biased': x[:,:,:4]+=8
    # Exactly 48 verified targets per node and seed; independent of all signal values.
    v_rng=np.random.default_rng(2026121811)
    v=v_rng.random((T,S,N)).argsort(axis=0).argsort(axis=0)<T//10
    return y,x,reported,v

def mixture(experts,risk):
    # Convex weights; small floor prevents singular weights after near-zero error.
    w=1/(risk+RISK_FLOOR)
    w/=w.sum(axis=-1,keepdims=True)
    return (w*experts).sum(-1)

def predict(x,reported,feedback):
    """Only observations, reported lineage and sparse post-prediction labels enter."""
    steps,seeds,n=x.shape
    rng=np.random.default_rng(2026121802)
    si=np.arange(seeds)[:,None,None]; ni=np.arange(n)[None,:,None]
    diag=np.eye(n,dtype=bool)[None]
    distance=np.full((seeds,n,n),8.)
    risk={name:np.ones((seeds,n,2 if name=='core_context' else 1,q))
          for name,q in [('adaptive_local',2),('adaptive_graph',4),('adaptive_duplicate',6),('core_global',6),('core_context',6)]}
    out=np.empty((steps,seeds,n,len(METHODS)))
    prev=None
    for t,xt in enumerate(x):
        priority=np.where(diag,2.,rng.random(distance.shape))
        score=np.where(diag,np.inf,distance+priority*1e-8)
        best=np.argsort(score,axis=-1)[...,:K-1]
        exploration=priority.copy(); exploration[si,ni,best]=2.
        peers=np.concatenate([best,exploration.argmin(-1)[...,None]],axis=-1)
        assert not np.any(peers==ni)
        assert np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
        px=xt[si,peers]
        w=1/(1+np.maximum(0,distance[si,ni,peers]-2))
        graph=(xt+(w*px).sum(-1))/(1+w.sum(-1))
        # Count each reported family at most once in total peer weight.
        # Own family has already contributed weight 1; exclude same-family peers.
        fam=reported[si,peers]
        copies=(fam[...,None]==fam[...,None,:]).sum(-1)
        pw=w/copies*(fam!=reported[...,None])
        prov=(xt+(pw*px).sum(-1))/(1+pw.sum(-1))
        now=np.stack([xt,graph,prov],axis=-1)
        smooth=now.copy() if prev is None else ALPHA*now+(1-ALPHA)*prev
        raw,ge,pe=np.moveaxis(now,-1,0)
        ema,gema,pema=np.moveaxis(smooth,-1,0)
        ctx=np.zeros((seeds,n),dtype=int) if t==0 else (np.abs(xt-x[t-1])>CONTEXT_THRESHOLD).astype(int)
        experts={'adaptive_local':np.stack([raw,ema],-1),
                 'adaptive_graph':np.stack([raw,ema,ge,gema],-1),
                 'adaptive_duplicate':np.stack([raw,ema,ge,gema,ge,gema],-1),
                 'core_global':np.stack([raw,ema,ge,gema,pe,pema],-1),
                 'core_context':np.stack([raw,ema,ge,gema,pe,pema],-1)}
        output=[raw,ema,ge,pe,(raw+ema+ge+gema)/4]
        sidx=np.arange(seeds)[:,None]; nidx=np.arange(n)[None,:]
        for name in ADAPTIVE:
            slot=ctx if name=='core_context' else np.zeros_like(ctx)
            output.append(mixture(experts[name],risk[name][sidx,nidx,slot]))
        out[t]=np.stack(output,-1)
        # Prediction is complete. Only finite feedback is visible to the learner.
        revealed=np.isfinite(feedback[t])
        safe=np.where(revealed,feedback[t],0)
        for name in ADAPTIVE:
            slot=ctx if name=='core_context' else np.zeros_like(ctx)
            old=risk[name][sidx,nidx,slot]
            err=(experts[name]-safe[...,None])**2
            risk[name][sidx,nidx,slot]=np.where(revealed[...,None],(1-RISK_ALPHA)*old+RISK_ALPHA*err,old)
        distance[si,ni,peers] += DIST_ALPHA*((xt[...,None]-px)**2-distance[si,ni,peers])
        prev=smooth
    return out

def checks():
    y,x,rep,v=environment('recurring'); x=x[:48,:3]; y=y[:48,:3]; rep=rep[:3]; v=v[:48,:3]
    fb=np.where(v,y,np.nan)
    a=predict(x,rep,fb)
    x2=x.copy(); x2[24:]+=300
    b=predict(x2,rep,fb)
    np.testing.assert_array_equal(a[:24],b[:24])
    fb2=fb.copy(); fb2[24:]=np.where(v[24:],y[24:]+100,np.nan)
    c=predict(x,rep,fb2)
    np.testing.assert_array_equal(a[:25],c[:25]) # current label is also unavailable
    hidden=y.copy(); hidden[~v]+=10000
    np.testing.assert_array_equal(a,predict(x,rep,np.where(v,hidden,np.nan)))
    np.testing.assert_array_equal(a[:,:, :, 2],a[:,:,:,3]) # unique reported families
    np.testing.assert_array_equal(a[:,:,:,METHODS.index('adaptive_duplicate')],a[:,:,:,METHODS.index('core_global')])
    assert np.isfinite(a).all()
    print('PASS: causal feedback, future isolation, hidden-label isolation, unique-lineage equivalence, finite output, peer constraints',flush=True)

def run():
    rows=[]; curves=[]
    for kind in SCENARIOS:
        y,x,rep,v=environment(kind)
        assert np.all(v.sum(0)==48)
        pred=predict(x,rep,np.where(v,y,np.nan))
        error=(pred-y[...,None])**2
        for i,m in enumerate(METHODS):
            for seed in range(S):
                es=error[:,seed,:,i]
                rows.append(dict(scenario=kind,method=m,seed=seed,mse=es.mean(),
                                 late_mse=es[120:].mean(),unverified_mse=es[~v[:,seed]].mean(),
                                 clean_mse=es[:,4:].mean() if kind=='biased' else es.mean(),
                                 deliveries=N*K if m in GRAPH_METHODS else 0,
                                 verified_fraction=.1 if m in ADAPTIVE else 0))
            for t,e in enumerate(error[:,:,:,i].mean((1,2))):
                curves.append(dict(scenario=kind,method=m,step=t,mse=e))
        print('Completed',kind,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(SCENARIOS)*len(METHODS)*S and not df.duplicated(['scenario','method','seed']).any()
    assert np.isfinite(df.mse).all() and df.mse.ge(0).all()
    return df,pd.DataFrame(curves)

def paired(df):
    rng=np.random.default_rng(11011)
    rows=[]
    for s in SCENARIOS:
        w=df[df.scenario==s].pivot(index='seed',columns='method',values='mse')
        for candidate in ('core_global','core_context'):
            for b in METHODS:
                if b==candidate: continue
                d=(w[candidate]-w[b]).to_numpy()
                lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
                rows.append(dict(scenario=s,candidate=candidate,baseline=b,delta_mse=d.mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)

def plots(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=summary.pivot(index='scenario',columns='method',values='mse').loc[list(SCENARIOS),list(METHODS)]
    fig,ax=plt.subplots(figsize=(12,6))
    ratio=p.div(p['raw'],axis=0)
    im=ax.imshow(np.log2(ratio),cmap='RdBu_r',vmin=-3,vmax=3,aspect='auto')
    ax.set_xticks(range(len(METHODS)),METHODS,rotation=35,ha='right')
    ax.set_yticks(range(len(SCENARIOS)),SCENARIOS)
    for i in range(len(SCENARIOS)):
        for j in range(len(METHODS)):
            val=ratio.iloc[i,j]
            ax.text(j,i,f'{val:.2f}×',ha='center',va='center',fontsize=8,color='white' if abs(np.log2(val))>1.8 else 'black')
    ax.set_title('EXP-011 | MSE relative to raw observation (lower is better)')
    fig.colorbar(im,ax=ax,label='log₂(MSE / raw MSE)')
    fig.tight_layout(); fig.savefig(out/'exp011_relative_mse.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.5))
    base=p[['adaptive_graph','adaptive_local','adaptive_duplicate']].min(axis=1)
    for m,marker,color in [('core_global','o','#1677aa'),('core_context','s','#a34273')]:
        ax.plot(100*(p[m]/base-1),np.arange(len(p)),marker=marker,label=m,color=color)
    ax.axvline(0,color='#444',lw=1); ax.set_yticks(range(len(p)),SCENARIOS); ax.invert_yaxis()
    ax.set_xlabel('Difference vs better adaptive baseline (%) | negative = lower MSE')
    ax.set_title('Integration trade-offs (descriptive; best baseline selected per scenario)')
    ax.legend(); ax.grid(axis='x',alpha=.25); fig.tight_layout()
    fig.savefig(out/'exp011_integration.png',dpi=150); plt.close(fig)

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    checks()
    df,curves=run()
    summary=df.groupby(['scenario','method'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    for name,data in [('per_seed',df),('summary',summary),('paired',paired(df)),('curves',curves)]:
        data.to_csv(out/f'exp011_{name}.csv',index=False)
    plots(summary,out)
    print(summary.pivot(index='scenario',columns='method',values='mse').round(4).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/exp011'))
    main(parser.parse_args().out)
