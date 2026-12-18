"""Sparse stream and causal estimators used by EXP-014."""
import numpy as np
from experiments import exp013 as old

PROBES=('return','offset12','noise2','blind3')
def episode(kind,phase,count):
    if kind=='return':
        y0,x0,rep,v=old.environment('shared',phase+10,count)
        yi,xi,_,_=old.environment('individual',phase+10,count)
        y0[160:320]=yi[160:320]
        x0[160:320]=xi[160:320]
        return y0,x0,rep,v
    base={'offset12':'stable','noise2':'stable','blind3':'shared'}.get(kind,kind)
    y,x,rep,v=old.environment(base,phase,count)
    if kind=='offset12': y+=12; x+=12
    if kind=='noise2': x=y+2*(x-y)
    if kind=='blind3': y[240:]+=3
    return y,x,rep,v

def calibrate(pred,feedback):
    """Only the eight most recent REVEALED residuals of the uncorrected forecast."""
    history=np.zeros(pred.shape[1:]+(8,))
    count=np.zeros(pred.shape[1:],dtype=int)
    out=np.empty_like(pred)
    for i,a in enumerate(pred):
        mu=history.mean(-1)
        out[i]=a+np.where((count>=8)&(np.abs(mu)>1),mu,0)
        ii,jj=np.where(np.isfinite(feedback[i]))
        history[ii,jj,count[ii,jj]%8]=feedback[i,ii,jj]-a[ii,jj]
        count[ii,jj]+=1
    return out

def stream(x,rep):
    """Reproduce EXP-013 peer draws. Store edge states before using feedback.
    x has shape (ticks,replicates,nodes). F has five exchangeable-set tokens
    (one distinguished centre). The network gets no absolute clock or node ID.
    """
    tmax,m,n=x.shape
    rng=np.random.default_rng(2026121802)
    si=np.arange(m)[:,None,None]
    ni=np.arange(n)[None,:,None]
    diag=np.eye(n,dtype=bool)[None]
    dist=np.full((m,n,n),8.)
    prob=np.full_like(dist,.25)
    frozen=prob.copy()
    bank=np.empty(x.shape+(6,))
    tokens=np.zeros(x.shape+(5,10),np.float32)
    extra={name:np.empty_like(x) for name in ('constant','current','history','both','sleep')}
    prev=None
    for t,xt in enumerate(x):
        priority=np.where(diag,2.,rng.random(dist.shape))
        score=np.where(diag,np.inf,dist+priority*1e-8)
        best=np.argsort(score,axis=-1)[...,:3]
        priority[si,ni,best]=2.
        peers=np.concatenate([best,priority.argmin(-1)[...,None]],axis=-1)
        assert not np.any(peers==ni) and np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
        ix=(si,ni,peers)
        px=xt[si,peers]
        delta=px-xt[...,None]
        w=1/(1+np.maximum(0,dist[ix]-2))
        fam=rep[si,peers]
        copies=(fam[...,None]==fam[...,None,:]).sum(-1)
        dedup=(fam!=rep[...,None])/copies
        pw=w/copies*(fam!=rep[...,None])
        def aggregate(z):
            return (xt+(z*px).sum(-1))/(1+z.sum(-1))
        now=np.stack([xt,aggregate(w),aggregate(pw)],-1)
        prev=now.copy() if prev is None else .5*now+.5*prev
        bank[t,...,::2]=now
        bank[t,...,1::2]=prev
        # Hidden state per directed edge. Sleeping version forgets per encounter.
        prob=.97*prob+.03*.25
        prior=prob[ix]
        sprior=.97*frozen[ix]+.03*.25
        lr=np.sqrt(10.)*np.exp(-.225*delta**2)
        def update(p):
            return (lr*p)/(1-p+lr*p)
        post=update(prior)
        spost=update(sprior)
        for key,z in [('constant',.25),('current',update(.25)),('history',prior),
                      ('both',post),('sleep',spost)]:
            extra[key][t]=aggregate(z*dedup)
        f=tokens[t]
        f[...,0,0]=1
        f[...,0,1]=xt/3
        f[...,1:,1]=px/3
        f[...,1:,2]=delta/3
        f[...,1:,3]=np.abs(delta)/3
        f[...,1:,4]=w
        f[...,1:,5]=dedup
        f[...,0,6]=0 if t==0 else (xt-x[t-1])/3
        f[...,1:,7]=np.log1p(dist[ix])/3
        f[...,1:,8]=prior
        f[...,1:,9]=post
        dist[ix]+=.15*(delta**2-dist[ix])
        prob[ix]=post
        frozen[ix]=spost
    return bank,extra,tokens

def checks():
    y,x,r,v=episode('copied',139,2)
    x=x[:64]; y=y[:64]; v=v[:64]
    fb=np.where(v,y,np.nan)
    bank,a,f=stream(x,r)
    np.testing.assert_array_equal(bank,old.graph_bank(x,r))
    x2=x.copy(); x2[31:]+=51
    b,k,g=stream(x2,r)
    np.testing.assert_array_equal(bank[:31],b[:31])
    np.testing.assert_array_equal(f[:31],g[:31])
    for key in a: np.testing.assert_array_equal(a[key][:31],k[key][:31])
    alt=fb.copy(); alt[31:]+=15
    p=calibrate(a['both'],fb)
    np.testing.assert_array_equal(p[:32],calibrate(a['both'],alt)[:32])
    np.testing.assert_array_equal(a['both'],calibrate(a['both'],fb*np.nan))
    hidden=y.copy(); hidden[~v]+=50
    np.testing.assert_array_equal(p,calibrate(a['both'],np.where(v,hidden,np.nan)))
    print('PASS peer bank exact, causal features, label isolation, calibration fallback',flush=True)
