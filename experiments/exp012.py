"""EXP-012: minimal selective aggregation with a causal, conservative gate."""
from pathlib import Path
import argparse, hashlib
import numpy as np
import pandas as pd
N,K,T,S=32,4,480,40
SCENARIOS=('stable','recurring','fast','shared','individual','biased','persistent',
           'persistent_switch','copied','wrong_provenance','heterogeneous','shared_to_individual')
METHODS=('raw','local_ema','graph','graph_ema','provenance_graph','provenance_ema',
         'core01','greedy','learned_local','plain_blend','core02')
GRAPH_METHODS=set(METHODS)-{'raw','local_ema','learned_local'}
ADAPTIVE=set(METHODS[6:])
DECAY=.95
RIDGE=1.
MIN_LABELS=4
MARGIN=1.

def environment(kind):
    idx=SCENARIOS.index(kind)
    ys=[]; xs=[]; reps=[]; masks=[]
    for seed in range(S):
        rng=np.random.default_rng(np.random.SeedSequence([2026121812,idx,seed,0]))
        groups=[rng.permutation(np.repeat(np.arange(4),8)) for _ in range(2)]
        lab=np.repeat(groups[0][None],T,axis=0)
        if kind in ('recurring','persistent_switch'): lab[160:320]=groups[1]
        if kind=='fast':
            for t in range(0,T,40): lab[t:t+40]=groups[t//40%2]
        if kind in ('shared','copied','wrong_provenance'): lab[:]=0
        if kind=='individual': lab[:]=np.arange(N)
        if kind=='heterogeneous':
            lab[:,:16]=0; lab[:,16:]=np.arange(16,32)
        if kind=='shared_to_individual':
            lab[:240]=0; lab[240:]=np.arange(N)
        latent=rng.normal(0,3,size=(T,N))
        if kind in ('persistent','persistent_switch'):
            rho=.95
            for t in range(1,T): latent[t]=rho*latent[t-1]+np.sqrt(1-rho*rho)*latent[t]
        y=np.take_along_axis(latent,lab,axis=1)
        e=rng.normal(size=y.shape); rep=np.arange(N)
        if kind in ('copied','wrong_provenance'):
            true=np.arange(N)//4; e=e[:,true]; rep=true.copy()
            if kind=='wrong_provenance': rep=rng.permutation(rep)
        x=y+e
        if kind=='biased': x[:,:4]+=8
        vrng=np.random.default_rng(np.random.SeedSequence([2026121812,idx,seed,1]))
        verified=vrng.random((T,N)).argsort(axis=0).argsort(axis=0)<T//10
        ys.append(y); xs.append(x); reps.append(rep); masks.append(verified)
    return np.stack(ys,1),np.stack(xs,1),np.stack(reps),np.stack(masks,1)

class Stats:
    """Exponentially discounted sufficient statistics; update only on verified labels."""
    def __init__(self,shape):
        self.w=np.zeros(shape); self.w2=np.zeros(shape)
        self.z=np.zeros(shape); self.z2=np.zeros(shape); self.d2=np.zeros(shape)
        self.n=np.zeros(shape,dtype=int)
    def coefficient(self,margin=0.):
        w=np.maximum(self.w,1e-12)
        avg=self.z/w
        var=np.maximum(0,self.z2/w-avg**2)
        neff=w*w/np.maximum(self.w2,1e-12)
        penalty=margin*np.sqrt(var/np.maximum(neff,1))*w
        a=np.clip((self.z-penalty)/(self.d2+RIDGE),0,1)
        return np.where(self.n>=MIN_LABELS,a,0.)
    def update(self,d,resid,mask):
        z=d*resid
        for name,value,decay in [('w',1.,DECAY),('w2',1.,DECAY**2),('z',z,DECAY),
                                 ('z2',z*z,DECAY),('d2',d*d,DECAY)]:
            old=getattr(self,name)
            setattr(self,name,np.where(mask,decay*old+value,old))
        self.n+=mask

def predict(x,reported,feedback):
    """Graph streams observed before prediction; finite feedback only after prediction."""
    steps,seeds,n=x.shape
    rng=np.random.default_rng(2026121802)
    si=np.arange(seeds)[:,None,None]; ni=np.arange(n)[None,:,None]
    diag=np.eye(n,dtype=bool)[None]; distance=np.full((seeds,n,n),8.)
    risk=np.ones((seeds,n,6)); prior_risk=np.ones_like(risk)
    local_stats=Stats((seeds,n)); gate_stats=Stats((seeds,n))
    out=np.empty((steps,seeds,n,len(METHODS)))
    gates=np.empty((steps,seeds,n,3)); prev=None
    for t,xt in enumerate(x):
        priority=np.where(diag,2.,rng.random(distance.shape))
        score=np.where(diag,np.inf,distance+priority*1e-8)
        best=np.argsort(score,axis=-1)[...,:K-1]
        exploration=priority.copy(); exploration[si,ni,best]=2.
        peers=np.concatenate([best,exploration.argmin(-1)[...,None]],axis=-1)
        assert not np.any(peers==ni) and np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
        px=xt[si,peers]
        w=1/(1+np.maximum(0,distance[si,ni,peers]-2))
        ge=(xt+(w*px).sum(-1))/(1+w.sum(-1))
        fam=reported[si,peers]; copies=(fam[...,None]==fam[...,None,:]).sum(-1)
        pw=w/copies*(fam!=reported[...,None])
        pe=(xt+(pw*px).sum(-1))/(1+pw.sum(-1))
        now=np.stack([xt,ge,pe],-1)
        smooth=now.copy() if prev is None else .5*now+.5*prev
        raw,ge,pe=np.moveaxis(now,-1,0); ema,gema,pema=np.moveaxis(smooth,-1,0)
        experts=np.stack([raw,ema,ge,gema,pe,pema],-1)
        # Exact previous architecture with same graph and input stream.
        iw=1/(prior_risk+.15); iw/=iw.sum(-1,keepdims=True)
        core01=(iw*experts).sum(-1)
        greedy=np.take_along_axis(experts,risk.argmin(-1)[...,None],-1)[...,0]
        # No averaging over duplicate experts: argmin chooses first in a tie.
        g=np.take_along_axis(experts,(2+risk[...,2:].argmin(-1))[...,None],-1)[...,0]
        a=local_stats.coefficient(); local=raw+a*(ema-raw)
        b_plain=gate_stats.coefficient(); b=gate_stats.coefficient(MARGIN)
        d=g-local
        plain=local+b_plain*d; core=local+b*d
        out[t]=np.stack([raw,ema,ge,gema,pe,pema,core01,greedy,local,plain,core],-1)
        gates[t]=np.stack([a,b_plain,b],-1)
        # All decisions above depend exclusively on observations and earlier verified labels.
        revealed=np.isfinite(feedback[t]); y=np.where(revealed,feedback[t],0)
        error=(experts-y[...,None])**2
        risk=np.where(revealed[...,None],DECAY*risk+(1-DECAY)*error,risk)
        prior_risk=np.where(revealed[...,None],.85*prior_risk+.15*error,prior_risk)
        local_stats.update(ema-raw,y-raw,revealed)
        gate_stats.update(d,y-local,revealed)
        distance[si,ni,peers]+=.15*((xt[...,None]-px)**2-distance[si,ni,peers])
        prev=smooth
    return out,gates

def checks():
    y,x,rep,v=environment('recurring'); x=x[:48,:3]; y=y[:48,:3]; rep=rep[:3]; v=v[:48,:3]
    fb=np.where(v,y,np.nan)
    p,g=predict(x,rep,fb)
    x2=x.copy(); x2[24:]+=300
    p2,g2=predict(x2,rep,fb); np.testing.assert_array_equal(p[:24],p2[:24]); np.testing.assert_array_equal(g[:24],g2[:24])
    fb2=fb.copy(); fb2[24:]=np.where(v[24:],y[24:]+100,np.nan)
    p2,g2=predict(x,rep,fb2); np.testing.assert_array_equal(p[:25],p2[:25]); np.testing.assert_array_equal(g[:25],g2[:25])
    hidden=y.copy(); hidden[~v]+=10000
    np.testing.assert_array_equal(p,predict(x,rep,np.where(v,hidden,np.nan))[0])
    p0,g0=predict(x,rep,np.full_like(y,np.nan))
    assert np.all(g0==0); np.testing.assert_array_equal(p0[...,0],p0[...,METHODS.index('core02')])
    np.testing.assert_array_equal(p[...,2],p[...,4]); np.testing.assert_array_equal(p[...,3],p[...,5])
    assert np.isfinite(p).all() and np.all((g>=0)&(g<=1)) and np.all(g[...,2]<=g[...,1]+1e-14)
    print('PASS: future observation/feedback isolation; current-label isolation; hidden-label isolation; no-feedback local fallback; unique lineage equivalence; gate bounds; distinct non-self peers',flush=True)

def run():
    rows=[]; curves=[]; gate_curves=[]
    for kind in SCENARIOS:
        y,x,rep,v=environment(kind); assert np.all(v.sum(0)==48)
        pred,gates=predict(x,rep,np.where(v,y,np.nan))
        error=(pred-y[...,None])**2
        for i,m in enumerate(METHODS):
            for seed in range(S):
                es=error[:,seed,:,i]
                rows.append(dict(scenario=kind,method=m,seed=seed,mse=es.mean(),
                                 late_mse=es[120:].mean(),post_midpoint_mse=es[240:].mean(),
                                 unverified_mse=es[~v[:,seed]].mean(),
                                 half_local_mse=es[:,16:].mean(),
                                 deliveries=N*K if m in GRAPH_METHODS else 0,
                                 verified_fraction=.1 if m in ADAPTIVE else 0.,
                                 graph_gate_mean=(gates[:,seed,:,2 if m=='core02' else 1].mean() if m in ('core02','plain_blend') else np.nan),
                                 zero_gate_fraction=((gates[:,seed,:,2 if m=='core02' else 1]==0).mean() if m in ('core02','plain_blend') else np.nan)))
            for t,e in enumerate(error[:,:,:,i].mean((1,2))):
                curves.append(dict(scenario=kind,method=m,step=t,mse=e))
        for t,values in enumerate(gates.mean((1,2))):
            gate_curves.append(dict(scenario=kind,step=t,local_ema_weight=values[0],plain_graph_weight=values[1],core02_graph_weight=values[2],
                                    zero_gate_fraction=(gates[t,:,:,2]==0).mean(),first_half_gate=gates[t,:,:16,2].mean(),second_half_gate=gates[t,:,16:,2].mean()))
        print('Completed',kind,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(SCENARIOS)*len(METHODS)*S and not df.duplicated(['scenario','method','seed']).any()
    assert np.isfinite(df.mse).all() and (df.mse>=0).all()
    return df,pd.DataFrame(curves),pd.DataFrame(gate_curves)

def paired(df):
    rng=np.random.default_rng(12012); rows=[]
    for scenario in SCENARIOS:
        w=df[df.scenario==scenario].pivot(index='seed',columns='method',values='mse')
        for baseline in METHODS:
            if baseline=='core02': continue
            d=(w.core02-w[baseline]).to_numpy()
            lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
            rows.append(dict(scenario=scenario,candidate='core02',baseline=baseline,delta_mse=d.mean(),relative_percent=100*d.mean()/w[baseline].mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)

def plots(summary,gates,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=summary.pivot(index='scenario',columns='method',values='mse').loc[list(SCENARIOS),list(METHODS)]
    fig,ax=plt.subplots(figsize=(13,7))
    ratio=p.div(p.raw,axis=0)
    im=ax.imshow(np.log2(ratio),cmap='RdBu_r',vmin=-3,vmax=3,aspect='auto')
    ax.set_xticks(range(len(METHODS)),METHODS,rotation=35,ha='right'); ax.set_yticks(range(len(SCENARIOS)),SCENARIOS)
    for i in range(len(SCENARIOS)):
        for j in range(len(METHODS)):
            val=ratio.iloc[i,j]
            ax.text(j,i,f'{val:.2f}×',ha='center',va='center',fontsize=8,color='white' if abs(np.log2(val))>1.8 else 'black')
    ax.set_title('EXP-012 | Relative MSE (raw = 1; lower is better)')
    fig.colorbar(im,ax=ax,label='log₂(MSE / raw MSE)')
    fig.tight_layout(); fig.savefig(out/'exp012_relative_mse.png',dpi=150); plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True)
    for ax,kind in zip(axs.ravel(),('shared','individual','heterogeneous','shared_to_individual')):
        p=gates[gates.scenario==kind]
        ax.plot(p.step,p.core02_graph_weight,label='Conservative',color='#137c80')
        ax.plot(p.step,p.plain_graph_weight,label='Plain',color='#a85f23',alpha=.8)
        if kind=='heterogeneous':
            ax.plot(p.step,p.first_half_gate,label='Shared half',ls='--',color='#3673b5')
            ax.plot(p.step,p.second_half_gate,label='Independent half',ls=':',color='#963a74')
        if kind=='shared_to_individual': ax.axvline(240,ls='--',color='gray',label='Shift')
        ax.set_title(kind.replace('_',' ')); ax.set_ylim(0,1); ax.grid(alpha=.2); ax.legend(fontsize=8,loc='upper right')
    fig.supxlabel('Time step'); fig.supylabel('Mean graph contribution weight'); fig.suptitle('Selective graph gate learns from earlier verified labels')
    fig.tight_layout(); fig.savefig(out/'exp012_gate.png',dpi=150); plt.close(fig)

def main(out):
    out.mkdir(parents=True,exist_ok=True)
    checks()
    df,curves,gates=run()
    summary=df.groupby(['scenario','method'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    for name,data in [('per_seed',df),('summary',summary),('paired',paired(df)),('curves',curves),('gate_curves',gates)]:
        data.to_csv(out/f'exp012_{name}.csv',index=False)
    plots(summary,gates,out)
    print(summary.pivot(index='scenario',columns='method',values='mse').round(4).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('results/exp012'))
    main(parser.parse_args().out)
