"""Independent root reproduction of preregistered aging gate protocol."""
import os,sys,json
from pathlib import Path
from itertools import product
from time import perf_counter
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
alpha,theta=.05,.15
primary=list(product([.25,.1],[0,4,16],[0.,.1]))
allarms=list(product([1.,.5,.25,.1,0.],[0,4,16],[0.,.1]))
candidates=[(np.inf,np.inf)]+list(product([4.,8.,16.,32.,64.,128.],[np.inf,16.]))
cases=list(product(t.MODES,u.j.LEVELS))
cal_seeds=list(range(360000,360032)); holdout_seeds=list(range(361000,361064))

def masks(seeds,length):
 return (np.stack([np.random.default_rng(np.random.SeedSequence([k,171])).random(length) for k in seeds],axis=1),np.stack([np.random.default_rng(np.random.SeedSequence([k,172])).random(length) for k in seeds],axis=1))
def compute(pred,y,seeds,arms,params):
 base,fast=pred[:,:,0],pred[:,:,1]; length,n=base.shape
 a,b=(base-y[:,:,0])**2,(fast-y[:,:,0])**2
 reward=(a-b)/(a+b+1e-12)
 avail,flip=masks(seeds,length);arms=np.asarray(arms);params=np.asarray(params)
 receive=avail[:,:,None]<arms[:,0]; direction=np.where(flip[:,:,None]<arms[:,2],-1.,1.)
 score=np.zeros((n,len(arms),len(params))); gate=np.zeros((length,n,len(arms),len(params)),bool)
 fade=2**(-1/params[:,0]); age=2**(-arms[:,1,None]/params[None,:,1]);
 for k in range(length):
  gate[k]=score>theta
  for d in (0,4,16):
   ix=arms[:,1]==d
   if not ix.any():continue
   old=score[:,ix,:]
   if k<d:score[:,ix,:]=old*fade;continue
   j=k-d; rec=receive[j][:,ix]; rr=reward[j,:,None]*direction[j][:,ix]
   val=rr[:,:,None]*age[ix,:]
   score[:,ix,:]=np.where(rec[:,:,None],old+alpha*(val-old),old*fade)
 return gate

def smoke():
 seeds=[350000,350001];x,m,y,_=t.draw(seeds,'p20','original');p,*_=u.replay(seeds,nets,x,m,y)
 arms=list(product([1.,0.],[0,4,16],[0.,.1])); params=[candidates[0],candidates[1],candidates[-1]]
 g=compute(p,y,seeds,arms,params);assert not g[:,:,6:,:].any()
 base,fast=p[:,:,0],p[:,:,1];a,b=(base-y[:,:,0])**2,(fast-y[:,:,0])**2;r=(a-b)/(a+b+1e-12);state=np.zeros(2);old=[]
 for k in range(len(base)): old.append(state>theta);state+=alpha*(r[k]-state)
 assert np.array_equal(g[:,:,0,0],old)
 yp=y.copy();yp[447:]+=10;gp=compute(p,yp,seeds,arms,params)
 for i,(_,d,_) in enumerate(arms):assert np.array_equal(g[:448+d,:,i,:],gp[:448+d,:,i,:])
 print('SMOKE PASS',flush=True)

def run(seeds,arms,params,phase):
 n=len(seeds);rows=[];usages=[];bases=[]
 for mode,contrast in cases:
  start=perf_counter();x,m,y,steps=t.draw(seeds,mode,contrast);p,*_=u.replay(seeds,nets,x,m,y);g=compute(p,y,seeds,arms,params)
  base,fast=(p[:,:,0]-y[:,:,0])**2,(p[:,:,1]-y[:,:,0])**2
  rep=np.zeros(base.shape,bool);rep[steps[:,1:,None]+np.arange(16),np.arange(n)[:,None,None]]=True
  quiet=np.r_[100:400,800:1200];cnt=rep.sum(0)
  delta=np.where(g,(fast-base)[:,:,None,None],0.)
  # Window means by seed, arm, candidate; baseline separately for identical paired metric.
  means=np.stack([base[100:].mean(0),np.where(cnt>0,(base*rep).sum(0)/np.maximum(cnt,1),np.nan),base[quiet].mean(0)])
  sums=np.stack([delta[100:].mean(0),(delta*rep[:,:,None,None]).sum(0)/np.maximum(cnt[:,None,None],1),delta[quiet].mean(0)])
  sums[1,cnt==0]=np.nan
  rows.append(sums+means[:,:,None,None]);bases.append(means)
  ur=np.stack([g[100:].mean(0),(g*rep[:,:,None,None]).sum(0)/np.maximum(cnt[:,None,None],1),g[quiet].mean(0)]);ur[1,cnt==0]=np.nan;usages.append(ur)
  print('SIM',phase,mode,contrast,round(perf_counter()-start,2),flush=True)
 return np.stack(rows),np.stack(bases),np.stack(usages)
def relative(rows,base):return 100*(rows.mean(2)/base.mean(2)[:,:,None,None]-1)
def evaluate(rr):
 avg=np.nanmean(rr,axis=0);worst=rr[:,2].max(0);violations=(rr[:,2]>1).sum(0);passed=(avg[0]<0)&(avg[1]<0)&(worst<=1)
 return avg,worst,violations,passed

def main():
 smoke();cal,cb,cu=run(cal_seeds,primary,candidates,'cal');cr=relative(cal,cb);av,worst,vio,passed=evaluate(cr)
 eligible=[k for k in range(1,len(candidates)) if passed[:,k].all()]
 if eligible:chosen=min(eligible,key=lambda k:av[0,:,k].mean()); diag=chosen
 else:
  chosen=None;diag=min(range(1,len(candidates)),key=lambda k:(int((~passed[:,k]).sum()),max(0.,float(worst[:,k].max()-1)),float(av[0,:,k].mean())))
 print('SELECTION',json.dumps({'selected':chosen,'diagnostic':diag,'parameters':candidates[diag],'eligible':eligible},allow_nan=True),flush=True)
 for k in range(len(candidates)):
  print('CAL',json.dumps([k,candidates[k],float(av[0,:,k].mean()),float(worst[:,k].max()),int(passed[:,k].sum())]),flush=True)
 # Lock the selection before opening the independent holdout; no tuning.
 params=[candidates[0],candidates[diag]]
 ho,hb,hu=run(holdout_seeds,allarms,params,'holdout');hr=relative(ho,hb);av,worst,vio,passed=evaluate(hr)
 for j,arm in enumerate(allarms):
  for k,p in enumerate(params):
   print('HO',json.dumps([list(arm),k,*av[:,j,k].tolist(),float(worst[j,k]),int(vio[j,k]),int(passed[j,k])]),flush=True)
 np.savez_compressed(ROOT/'aging_raw.npz',cal=cal,cal_base=cb,cal_usage=cu,holdout=ho,holdout_base=hb,holdout_usage=hu,cal_seeds=cal_seeds,holdout_seeds=holdout_seeds,cal_arms=primary,ho_arms=allarms,candidates=candidates,params=params,cases=np.array(cases),selected=-1 if chosen is None else chosen,diagnostic=diag)
if __name__=='__main__':main()
