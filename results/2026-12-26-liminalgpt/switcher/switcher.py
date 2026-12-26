"""Portable loader plus original executed analysis suffix. Run with path to exact PR15 experiments/ directory."""
import os,sys,json,hashlib
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import exp015u as u
import exp015t as t
nets=u.load()
from itertools import product
from time import perf_counter
params=np.array(list(product([.05,.1,.2,.4],[0,.02,.04,.08,.15,.3])))
case_list=list(product(t.MODES, u.j.LEVELS))
method_names=['base','fast','council','half']+['gate_'+str(a)+'_'+str(b) for a,b in params]
def gate(pred,y):
    # Score carries only feedback received strictly earlier than the current step.
    base,fast=pred[:,:,0],pred[:,:,1]
    n=pred.shape[1]; out=np.zeros((len(pred),n,len(params)),bool)
    scores=np.zeros((n,len(params)))
    with np.errstate(divide='ignore',invalid='raise'):
        lb=(base-y[:,:,0])**2; lf=(fast-y[:,:,0])**2
        reward=(lb-lf)/(lb+lf+1e-12)
    for k in range(len(base)):
        out[k]=scores>params[:,1]
        scores+=(reward[k,:,None]-scores)*params[:,0]
    return np.where(out,fast[:,:,None],base[:,:,None]),out
# Verify a perturbation to current/future feedback doesn't change the gate through this step.
seeds=[330000,330001]
x,m,y,_=t.draw(seeds,"p20","original")
pred,*_=u.replay(seeds,nets,x,m,y)
gt,sel=gate(pred,y)
yp=y.copy();yp[447:]+=10.
gp,sp=gate(pred,yp)
assert np.array_equal(gt[:448],gp[:448]) and np.array_equal(sel[:448],sp[:448])
xp=x.copy(); xp[448:]+=9.
predp,*_=u.replay(seeds,nets,xp,m,yp)
assert np.array_equal(pred[:448],predp[:448])
print('causal gate smoke PASS',flush=True)
def measure(seeds):
    arr=[]; rates=[]
    for mode,level in case_list:
        start=perf_counter()
        x,m,y,steps=t.draw(seeds,mode,level)
        pred,*_=u.replay(seeds,nets,x,m,y)
        gated,choices=gate(pred,y)
        preds=np.concatenate([pred[:,:,[0,1,9,2]],gated],axis=2)
        loss=(preds-y)**2
        repeated=np.zeros(loss.shape[:2],bool)
        win=steps[:,1:,None]+np.arange(16)
        repeated[win,np.arange(len(seeds))[:,None,None]]=True
        repeat_loss=np.where(repeated[...,None],loss,0.).sum(0)/max(1,16*(steps.shape[1]-1))
        if not repeated.any(): repeat_loss[:]=np.nan
        quiet=np.concatenate([loss[100:400],loss[800:]],axis=0).mean(0)
        arr.append(np.stack([loss[100:].mean(0),repeat_loss,quiet]))
        rates.append(np.stack([choices[100:].mean(0),(choices*repeated[...,None]).sum(0)/max(1,16*(steps.shape[1]-1)),np.concatenate([choices[100:400],choices[800:]],axis=0).mean(0)]))
        print('sim',len(seeds),mode,level,'secs=',round(perf_counter()-start,2),flush=True)
    return np.stack(arr),np.stack(rates)
def ratios(arr):
    mean=arr.mean(2)
    return mean/mean[:,:,[0]]-1.
def evaluate(cal):
    r=ratios(cal)
    full=np.nanmean(r[:,0],axis=0)
    quiet=r[:,2].max(0)
    idx=np.arange(4,len(full))
    safe=idx[quiet[idx]<=.01]
    best_all=int(idx[np.argmin(full[idx])])
    best_safe=int(safe[np.argmin(full[safe])]) if len(safe) else 0
    print('CAL best_safe',method_names[best_safe],'best_unconstrained',method_names[best_all],flush=True)
    for k in idx:
        print('CAL',method_names[k],round(100*full[k],4),round(100*quiet[k],4),int((r[:,2,k]>.01).sum()),flush=True)
    return best_safe,best_all
cal,_=measure(list(range(320000,320032)))
safe,best=evaluate(cal)
# Calibration completed, chosen gate frozen before measure on holdout.
ho,hr=measure(list(range(321000,321064)))
rr=ratios(ho)
sel=sorted(set([0,1,2,3,safe,best]))
bs=np.random.default_rng(20261226).integers(64,size=(2000,64))
print('HOLDOUT: equal-weight per-condition changes vs base (lower is better).',flush=True)
for k in sel:
    changes=[]
    for ix in bs:
        r=ratios(ho[:,:,ix,:])
        changes.append(np.nanmean(r[:,:,k],axis=0))
    changes=np.array(changes)
    summaries=[]
    for w in range(3):
        a=rr[:,w,k]
        summaries.append([round(100*np.nanmean(a),3),*[round(100*x,3) for x in np.quantile(changes[:,w],[.025,.975])]])
    print('HO',method_names[k], 'full_repeat_quiet_pct_ci=',summaries,
          'quiet_fails',int((rr[:,2,k]>.01).sum()),'worst_quiet_pct',round(100*rr[:,2,k].max(),3),
          'full_fails',int((rr[:,0,k]>.01).sum()),flush=True)
for k in set([safe,best]):
    if k==0:continue
    print('GATE',method_names[k], 'mean_full_repeat_quiet_fast_fraction', np.nanmean(hr[:,:,:,k-4],axis=(0,2)).round(4).tolist(),flush=True)
    for n,(mode,level) in enumerate(case_list):
        print('CASE',method_names[k],mode,level,np.round(100*rr[n,:,k],3).tolist(),flush=True)
