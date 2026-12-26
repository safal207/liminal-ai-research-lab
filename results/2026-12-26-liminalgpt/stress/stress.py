import os,sys,json
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
ROOT=Path(__file__).resolve().parent
# Use exact archived source when supplied, otherwise the parent Git checkout.
source = ROOT/'source'/'experiments'
if not source.is_dir(): source = ROOT.parents[2]/'experiments'
sys.path.insert(0,str(source))
import exp015u as u
import exp015t as t
nets=u.load()
from itertools import product
from time import perf_counter
alpha,theta=.05,.15
configs=list(product([1.,.5,.25,.10,0.],[0,4,16],[0.,.10]))
cfg=np.array(configs)
cases=list(product(t.MODES,u.j.LEVELS))
seeds=list(range(340000,340064))
n=len(seeds)
names=['base','fast','council','half']+['gate_rate%g_delay%d_flip%g'%tuple(v) for v in configs]
def masks(seeds,length):
    avail=np.stack([np.random.default_rng(np.random.SeedSequence([k,171])).random(length) for k in seeds],axis=1)
    flip=np.stack([np.random.default_rng(np.random.SeedSequence([k,172])).random(length) for k in seeds],axis=1)
    return avail,flip
def gated(pred,y,seeds):
    base,fast=pred[:,:,0],pred[:,:,1]
    length,n=base.shape
    avail,flip=masks(seeds,length)
    receive=(avail[:,:,None]<cfg[:,0])
    direction=np.where(flip[:,:,None]<cfg[:,2],-1.,1.)
    a=(base-y[:,:,0])**2;b=(fast-y[:,:,0])**2
    rewards=(a-b)/(a+b+1e-12)
    out=np.zeros((length,n,len(configs)),bool)
    score=np.zeros((n,len(configs)))
    for k in range(length):
        out[k]=score>theta
        for d in (0,4,16):
            if k<d: continue
            j=k-d
            i=cfg[:,1]==d
            val=rewards[j,:,None]*direction[j][:,i]
            s=score[:,i]
            score[:,i]=np.where(receive[j][:,i],s+alpha*(val-s),s)
    result=np.where(out,fast[:,:,None],base[:,:,None])
    assert np.array_equal(result[:,:,cfg[:,0]==0],np.broadcast_to(base[:,:,None],(length,n,6)))
    return result,out
# Tests: zero feedback base; immediate full feedback exact parity with original gate;
# delayed future y perturbation cannot affect forecasts through the delivery step.
def test():
    tiny=[350000,350001]
    x,m,y,_=t.draw(tiny,'p20','original')
    p,*_=u.replay(tiny,nets,x,m,y)
    g,o=gated(p,y,tiny)
    base,fast=p[:,:,0],p[:,:,1]
    a=(base-y[:,:,0])**2;b=(fast-y[:,:,0])**2
    reward=(a-b)/(a+b+1e-12)
    state=np.zeros(len(tiny)); control=[]
    for k in range(len(base)):
        control.append(state>theta)
        state+=alpha*(reward[k]-state)
    assert np.array_equal(o[:,:,configs.index((1.,0,0.))],np.array(control))
    changed=y.copy();changed[447:]+=10.
    xp=x.copy();xp[448:]+=9.
    pp,*_=u.replay(tiny,nets,xp,m,changed)
    assert np.array_equal(p[:448],pp[:448])
    gp,op=gated(p,changed,tiny)
    for d in (0,4,16):
        ix=cfg[:,1]==d
        assert np.array_equal(o[:448+d,:,ix],op[:448+d,:,ix])
        assert np.array_equal(g[:448+d,:,ix],gp[:448+d,:,ix])
    print("SMOKE PASS: zero feedback base, original full parity, delivery causality (0/4/16)",flush=True)
test()
arr=[];usage=[]
for mode,contrast in cases:
    start=perf_counter()
    x,m,y,steps=t.draw(seeds,mode,contrast)
    p,*_=u.replay(seeds,nets,x,m,y)
    g,o=gated(p,y,seeds)
    pred=np.concatenate([p[:,:,[0,1,9,2]],g],2)
    loss=(pred-y)**2
    repeated=np.zeros(loss.shape[:2],bool)
    repeated[steps[:,1:,None]+np.arange(16),np.arange(n)[:,None,None]]=True
    count=16*(steps.shape[1]-1)
    repeat=(loss*repeated[...,None]).sum(0)/max(1,count)
    ruse=(o*repeated[...,None]).sum(0)/max(1,count)
    if not repeated.any(): repeat[:]=np.nan; ruse[:]=np.nan
    arr.append(np.stack([loss[100:].mean(0),repeat,np.concatenate([loss[100:400],loss[800:]]).mean(0)]))
    usage.append(np.stack([o[100:].mean(0),ruse,np.concatenate([o[100:400],o[800:]]).mean(0)]))
    print("SIM",mode,contrast,round(perf_counter()-start,2),flush=True)
results=np.stack(arr); usage=np.stack(usage)
def rel(ar):
    mean=ar.mean(2)
    return mean/mean[:,:,[0]]-1.
r=rel(results)
rng=np.random.default_rng(20261227)
bt=np.stack([np.nanmean(rel(results[:,:,ix,:]),axis=0) for ix in rng.integers(n,size=(1000,n))])
summary=[]
for i,name in enumerate(names):
    val=100*np.nanmean(r[:,:,i],axis=0)
    ci=np.quantile(100*bt[:,:,i],[.025,.975],axis=0).T
    worst=100*r[:,2,i].max()
    fails=int((r[:,2,i]>.01).sum())
    passed=bool(val[0]<0 and val[1]<0 and worst<=1.)
    full_fails=int((r[:,0,i]>.01).sum())
    use=np.nanmean(usage[:,:,:,i-4],axis=(0,2)) if i>=4 else np.full(3,np.nan)
    row=[name,*val.tolist(),*ci.flatten().tolist(),worst,fails,full_fails,int(passed),*(100*use).tolist()]
    summary.append(row)
    print("SUMMARY",json.dumps(row,allow_nan=True),flush=True)
for c,(mode,contrast) in enumerate(cases):
    print("PERCASE",json.dumps([mode,contrast,np.round(100*r[c].T,9).tolist()],allow_nan=True),flush=True)
# Root adds durable output; analytical suffix above identical to independent run.
np.savez_compressed(ROOT/'stress_raw.npz',results=results,usage=usage,seeds=seeds,cases=np.array(cases),names=np.array(names),configs=cfg)
