"""Binary group ablation with separate development and holdout seeds."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
N,K,T=32,4,480
SCENARIOS=('stable','recurring','fast','shared','individual','biased','persistent',
           'persistent_switch','copied','wrong_provenance','heterogeneous','shared_to_individual')
TOGGLES=('local_ema','topology','lineage','graph_ema','routing','margin','warmup','discount')
GROUPS={'full':(), 'A':TOGGLES[:4], 'B':TOGGLES[4:], 'A1':TOGGLES[:2], 'A2':TOGGLES[2:4],
        'B1':TOGGLES[4:6], 'B2':TOGGLES[6:8]}
for prefix in ('A1','A2','B1','B2'):
    for i,name in enumerate(GROUPS[prefix]): GROUPS[prefix+str(i+1)]=(name,)
DEV,HOLD=12,24
MARGIN=1.; RIDGE=1.

def environment(kind,phase,seeds):
    idx=SCENARIOS.index(kind); ys=[]; xs=[]; reps=[]; masks=[]
    for seed in range(seeds):
        rng=np.random.default_rng(np.random.SeedSequence([2026121813,phase,idx,seed,0]))
        groups=[rng.permutation(np.repeat(np.arange(4),8)) for _ in range(2)]
        lab=np.repeat(groups[0][None],T,axis=0)
        if kind in ('recurring','persistent_switch'): lab[160:320]=groups[1]
        if kind=='fast':
            for t in range(0,T,40): lab[t:t+40]=groups[t//40%2]
        if kind in ('shared','copied','wrong_provenance'): lab[:]=0
        if kind=='individual': lab[:]=np.arange(N)
        if kind=='heterogeneous': lab[:,:16]=0; lab[:,16:]=np.arange(16,32)
        if kind=='shared_to_individual': lab[:240]=0; lab[240:]=np.arange(N)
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
        vrng=np.random.default_rng(np.random.SeedSequence([2026121813,phase,idx,seed,1]))
        verified=vrng.random((T,N)).argsort(axis=0).argsort(axis=0)<T//10
        ys.append(y); xs.append(x); reps.append(rep); masks.append(verified)
    return np.stack(ys,1),np.stack(xs,1),np.stack(reps),np.stack(masks,1)

def graph_bank(x,reported,adaptive=True):
    """Same reference graph; fixed-ranking ablation retains learned edge weights."""
    steps,seeds,n=x.shape
    rng=np.random.default_rng(2026121802)
    si=np.arange(seeds)[:,None,None]; ni=np.arange(n)[None,:,None]
    diag=np.eye(n,dtype=bool)[None]; distance=np.full((seeds,n,n),8.)
    out=np.empty((steps,seeds,n,6)); prev=None; fixed=None
    for t,xt in enumerate(x):
        priority=np.where(diag,2.,rng.random(distance.shape))
        score=np.where(diag,np.inf,distance+priority*1e-8)
        if adaptive: best=np.argsort(score,axis=-1)[...,:K-1]
        else:
            if fixed is None: fixed=np.argsort(priority,axis=-1)[...,:K-1]
            best=fixed
        exploration=priority.copy(); exploration[si,ni,best]=2.
        peers=np.concatenate([best,exploration.argmin(-1)[...,None]],axis=-1)
        assert not np.any(peers==ni) and np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
        px=xt[si,peers]; w=1/(1+np.maximum(0,distance[si,ni,peers]-2))
        ge=(xt+(w*px).sum(-1))/(1+w.sum(-1))
        fam=reported[si,peers]; copies=(fam[...,None]==fam[...,None,:]).sum(-1)
        pw=w/copies*(fam!=reported[...,None]); pe=(xt+(pw*px).sum(-1))/(1+pw.sum(-1))
        now=np.stack([xt,ge,pe],-1); smooth=now.copy() if prev is None else .5*now+.5*prev
        raw,ge,pe=np.moveaxis(now,-1,0); ema,gema,pema=np.moveaxis(smooth,-1,0)
        out[t]=np.stack([raw,ema,ge,gema,pe,pema],-1)
        distance[si,ni,peers]+=.15*((xt[...,None]-px)**2-distance[si,ni,peers]); prev=smooth
    return out

class Stats:
    def __init__(self,shape):
        self.w=np.zeros(shape); self.w2=np.zeros(shape); self.z=np.zeros(shape)
        self.z2=np.zeros(shape); self.d2=np.zeros(shape); self.n=np.zeros(shape,dtype=int)
    def coefficient(self,margin,min_labels):
        w=np.maximum(self.w,1e-12); avg=self.z/w
        var=np.maximum(0,self.z2/w-avg**2); neff=w*w/np.maximum(self.w2,1e-12)
        penalty=margin*np.sqrt(var/np.maximum(neff,1))*w
        a=np.clip((self.z-penalty)/(self.d2+RIDGE),0,1)
        return np.where(self.n>=min_labels,a,0.)
    def update(self,d,resid,mask,decay):
        z=d*resid
        for name,value,rate in [('w',1.,decay),('w2',1.,decay**2),('z',z,decay),('z2',z*z,decay),('d2',d*d,decay)]:
            old=getattr(self,name); setattr(self,name,np.where(mask,rate*old+value,old))
        self.n+=mask

def predict(banks,feedback,ids):
    """Vectorized configurations; graph bank never receives labels."""
    steps,seeds,n=feedback.shape; q=len(ids)
    off=[set(GROUPS[i]) for i in ids]
    local_on=np.array(['local_ema' not in s for s in off])[:,None,None]
    margin=np.array(['margin' not in s for s in off],float)[:,None,None]
    min_labels=np.array([1 if 'warmup' in s else 4 for s in off])[:,None,None]
    decay=np.array([1. if 'discount' in s else .95 for s in off])[:,None,None]
    allow=np.ones((q,4),bool)
    for i,s in enumerate(off):
        if 'lineage' in s: allow[i,2:]=False
        if 'graph_ema' in s: allow[i,[1,3]]=False
        if 'routing' in s: allow[i,1:]=False
    allow=allow[:,None,None,:]
    risk=np.ones((q,seeds,n,6)); local_stats=Stats((q,seeds,n)); gate_stats=Stats((q,seeds,n))
    out=np.empty((steps,q,seeds,n)); gates=np.empty_like(out)
    topology=[('topology' not in s) for s in off]
    for t in range(steps):
        experts=np.stack([banks[b][t] for b in topology],axis=0)
        raw,ema=np.moveaxis(experts[...,:2],-1,0)
        selected=2+np.where(allow,risk[...,2:],np.inf).argmin(-1)
        g=np.take_along_axis(experts,selected[...,None],-1)[...,0]
        a=local_stats.coefficient(0.,min_labels)*local_on
        local=raw+a*(ema-raw); b=gate_stats.coefficient(margin,min_labels)
        d=g-local
        out[t]=local+b*d; gates[t]=b
        # only after the current prediction
        revealed=np.broadcast_to(np.isfinite(feedback[t]),(q,seeds,n))
        y=np.where(revealed,feedback[t][None],0)
        e=(experts-y[...,None])**2
        # Discounted risk exact reference for .95; cumulative mean with one pseudo-observation otherwise.
        rate=np.where(decay==1.,1/(gate_stats.n+2),1-decay)
        risk=np.where(revealed[...,None],(1-rate[...,None])*risk+rate[...,None]*e,risk)
        local_stats.update(ema-raw,y-raw,revealed,decay)
        gate_stats.update(d,y-local,revealed,decay)
    return out,gates

def checks():
    y,x,rep,v=environment('recurring',0,2); x=x[:48]; y=y[:48]; v=v[:48]
    fb=np.where(v,y,np.nan)
    bank={b:graph_bank(x,rep,b) for b in (True,False)}
    p,g=predict(bank,fb,['full','B','A','B12'])
    x2=x.copy(); x2[24:]+=300
    b2={b:graph_bank(x2,rep,b) for b in (True,False)}
    p2,g2=predict(b2,fb,['full','B','A','B12'])
    np.testing.assert_array_equal(p[:24],p2[:24]); np.testing.assert_array_equal(g[:24],g2[:24])
    fb2=fb.copy(); fb2[24:]=np.where(v[24:],y[24:]+100,np.nan)
    p2,g2=predict(bank,fb2,['full','B','A','B12'])
    np.testing.assert_array_equal(p[:25],p2[:25]); np.testing.assert_array_equal(g[:25],g2[:25])
    hidden=y.copy(); hidden[~v]+=1e6
    np.testing.assert_array_equal(p,predict(bank,np.where(v,hidden,np.nan),['full','B','A','B12'])[0])
    p0,g0=predict(bank,np.full_like(y,np.nan),['full','B','A','B12'])
    assert np.all(g0==0); np.testing.assert_array_equal(p0,np.broadcast_to(x[:,None],p0.shape))
    assert np.isfinite(p).all() and np.all((g>=0)&(g<=1))
    print('PASS: future and current label isolation, hidden-label isolation, no-label fallback, gate bounds, unique peers',flush=True)

def build_phase(phase,seeds):
    data={}
    for s in SCENARIOS:
        y,x,rep,v=environment(s,phase,seeds); assert np.all(v.sum(0)==48)
        data[s]=(y,v,{b:graph_bank(x,rep,b) for b in (True,False)})
    print('Prepared phase',phase,'with',seeds,'seeds',flush=True)
    return data

def evaluate(data,ids,phase,controls=False):
    rows=[]
    for s,(y,v,bank) in data.items():
        p,g=predict(bank,np.where(v,y,np.nan),ids)
        seeds=y.shape[1]
        for j,c in enumerate(ids):
            e=(p[:,j]-y)**2
            for seed in range(seeds):
                err=e[:,seed]
                rows.append(dict(phase=phase,scenario=s,config=c,seed=seed,mse=err.mean(),post_mse=err[240:].mean(),
                                 unverified_mse=err[~v[:,seed]].mean(),gate_mean=g[:,j,seed].mean(),zero_gate=(g[:,j,seed]==0).mean()))
        if controls:
            for c,k in [('raw',0),('graph',2),('provenance_graph',4),('graph_ema',3),('provenance_ema',5)]:
                e=(bank[True][...,k]-y)**2
                for seed in range(seeds):
                    err=e[:,seed]
                    rows.append(dict(phase=phase,scenario=s,config=c,seed=seed,mse=err.mean(),post_mse=err[240:].mean(),
                                     unverified_mse=err[~v[:,seed]].mean(),gate_mean=np.nan,zero_gate=np.nan))
    return pd.DataFrame(rows)

def rank(df,c):
    p=df.groupby(['scenario','config'])[['mse','post_mse']].mean()
    raw=p.xs('raw',level='config'); full=p.xs('full',level='config'); a=p.xs(c,level='config')
    ratio=a.mse/raw.mse; individual=ratio.loc['individual']
    shift=a.loc['shared_to_individual','post_mse']/full.loc['shared_to_individual','post_mse']
    violation=max(0.,individual-1.05)+max(0.,shift-1.05)
    return dict(config=c,score=ratio.mean(),individual_ratio=individual,post_shift_ratio=shift,violation=violation,feasible=violation==0.)

def key(r): return (not r['feasible'],r['violation'],r['score'],r['config'])

def search(data):
    df=evaluate(data,['full'],'development',True); tested=['full']; path=[]
    parent=''
    for depth in range(3):
        children=['A','B'] if depth==0 else [parent+'1',parent+'2']
        df=pd.concat([df,evaluate(data,children,'development')],ignore_index=True); tested.extend(children)
        metrics=[rank(df,c) for c in children]; winner=min(metrics,key=key)['config']
        path.append(dict(depth=depth+1,compared=children,winner=winner,metrics=metrics))
        print('Depth',depth+1,[(m['config'],round(m['score'],4),m['feasible']) for m in metrics],'follow',winner,flush=True)
        parent=winner
    winner=min([rank(df,c) for c in tested],key=key)['config']
    return df,dict(tested=tested,path=path,winner=winner,disabled=list(GROUPS[winner]),ranking=[rank(df,c) for c in tested])

def paired(df,winner):
    rng=np.random.default_rng(13013); rows=[]
    for s in SCENARIOS:
        wide=df[df.scenario==s].pivot(index='seed',columns='config',values='mse')
        for c in wide.columns:
            if c=='full' or c in ('raw','graph','graph_ema','provenance_graph','provenance_ema'): continue
            for base in ('full','raw','graph') if c==winner else ('full',):
                d=(wide[c]-wide[base]).to_numpy(); lo,hi=np.quantile(rng.choice(d,(5000,len(d))).mean(1),[.025,.975])
                rows.append(dict(scenario=s,config=c,baseline=base,delta_mse=d.mean(),relative_percent=100*d.mean()/wide[base].mean(),ci_low=lo,ci_high=hi))
    return pd.DataFrame(rows)

def plots(summary,path,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=summary[summary.phase=='holdout'].pivot(index='scenario',columns='config',values='mse').loc[list(SCENARIOS)]
    ids=path['tested']; ratio=p[ids].div(p['full'],axis=0)
    fig,ax=plt.subplots(figsize=(11,6.6))
    im=ax.imshow(np.log2(ratio),cmap='RdBu_r',vmin=-1.5,vmax=1.5,aspect='auto')
    ax.set_xticks(range(len(ids)),[c+(' ★' if c==path['winner'] else '') for c in ids]); ax.set_yticks(range(len(SCENARIOS)),SCENARIOS)
    for i in range(len(SCENARIOS)):
        for j in range(len(ids)):
            val=ratio.iloc[i,j]; ax.text(j,i,f'{val:.2f}×',ha='center',va='center',fontsize=8,color='white' if abs(np.log2(val))>1 else 'black')
    ax.set_title('Holdout MSE relative to full CORE 0.2 (lower is better)')
    fig.colorbar(im,ax=ax,label='log₂(MSE / full MSE)'); fig.tight_layout(); fig.savefig(out/'exp013_holdout.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,6)); ax.axis('off')
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    ax.text(.5,.91,'Full CORE 0.2',ha='center',va='center',fontsize=14,bbox=dict(boxstyle='round',fc='#edf2fb',ec='#4c6288'))
    previous=(.5,.87)
    for i,level in enumerate(path['path']):
        y=.72-i*.26
        for j,m in enumerate(level['metrics']):
            x=.28+j*.44; c=m['config']; win=c==level['winner']
            ax.annotate('',xy=(x,y+.065),xytext=previous,arrowprops=dict(arrowstyle='->',color='#708090'))
            label=c+' — '+', '.join(GROUPS[c])+'\nscore '+f"{m['score']:.3f}"+(' | feasible' if m['feasible'] else ' | constraint failed')
            ax.text(x,y,label,ha='center',va='center',fontsize=10,bbox=dict(boxstyle='round,pad=.5',fc='#d8f3e8' if win else '#f0f2f5',ec='#228b69' if win else '#9ba6b7'),wrap=True)
            if win: next_parent=(x,y-.065)
        previous=next_parent
    ax.set_title('Development binary search: split both halves, follow one branch\nLower score is better; holdout not used for decisions',fontsize=14)
    fig.tight_layout(); fig.savefig(out/'exp013_binary_path.png',dpi=150); plt.close(fig)

def main(out):
    out.mkdir(parents=True,exist_ok=True); checks()
    dev=build_phase(0,DEV); devrows,path=search(dev); del dev
    # Persist the development decision BEFORE generating holdout samples.
    with (out/'exp013_locked_path.json').open('w') as f: json.dump(path,f,indent=2,default=lambda value: value.item() if isinstance(value,np.generic) else str(value))
    print('LOCKED',path['winner'],path['disabled'],flush=True)
    hold=build_phase(1,HOLD); holdrows=evaluate(hold,path['tested'],'holdout',True); del hold
    df=pd.concat([devrows,holdrows],ignore_index=True)
    expected=len(SCENARIOS)*(len(path['tested'])+5)*(DEV+HOLD)
    assert len(df)==expected and not df.duplicated(['phase','scenario','config','seed']).any()
    assert len(path['tested'])==7 and np.isfinite(df.mse).all()
    summary=df.groupby(['phase','scenario','config'],sort=False).mean(numeric_only=True).drop(columns='seed').reset_index()
    df.to_csv(out/'exp013_per_seed.csv',index=False); summary.to_csv(out/'exp013_summary.csv',index=False)
    paired(holdrows,path['winner']).to_csv(out/'exp013_paired.csv',index=False)
    plots(summary,path,out)
    print(summary[summary.phase=='holdout'].pivot(index='scenario',columns='config',values='mse').round(4).to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,default=Path('results/exp013')); main(parser.parse_args().out)
