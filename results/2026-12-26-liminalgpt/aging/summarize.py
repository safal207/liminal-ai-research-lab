import csv,json,sys
from pathlib import Path
import numpy as np
R=Path(__file__).parent
p=np.load(R/'aging_raw.npz',allow_pickle=False); cal=p['cal']; cb=p['cal_base'];ho=p['holdout'];hb=p['holdout_base'];cands=p['candidates'];ca=p['cal_arms'];ha=p['ho_arms'];params=p['params'];cases=p['cases'];d=int(p['diagnostic']);sel=int(p['selected']);
assert cal.shape==(21,3,32,12,13) and ho.shape==(21,3,64,30,2)
def relative(a,b):return 100*(a.mean(2)/b.mean(2)[:,:,None,None]-1)
def metrics(r):
 m=np.nanmean(r,axis=0);w=r[:,2].max(0);v=(r[:,2]>1).sum(0);return m,w,v,(m[0]<0)&(m[1]<0)&(w<=1)
cr=relative(cal,cb);cm,cw,cv,cp=metrics(cr);h=relative(ho,hb);hm,hw,hv,hp=metrics(h)
assert np.array_equal(ho[:,:,:,24:,:],np.broadcast_to(hb[:,:,:,None,None],ho[:,:,:,24:,:].shape),equal_nan=True)
assert np.array_equal(ho[:,:,:,0,:],np.broadcast_to(ho[:,:,:,0,0,None],ho[:,:,:,0,:].shape),equal_nan=True)
print('PASS: raw, zero feedback exact equality, full immediate clean old=aged equality; calibration',cal.shape,'holdout',ho.shape)
with (R/'calibration_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['candidate','half_life','reward_age_half_life','mean_full_pct','mean_repeat_pct','max_quiet_pct','passed_primary_arms']);
 for k,(g,a) in enumerate(cands):w.writerow([k,g,a,cm[0,:,k].mean(),cm[1,:,k].mean(),cw[:,k].max(),cp[:,k].sum()])
with (R/'holdout_summary.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['rate','delay','flip','method','full_pct','repeat_pct','quiet_pct','worst_quiet_pct','quiet_violations','passed'])
 for j,arm in enumerate(ha):
  for k,method in enumerate(['no_aging','aging']):w.writerow([*arm,method,*hm[:,j,k],hw[j,k],hv[j,k],int(hp[j,k])])
with (R/'holdout_by_condition.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['mode','contrast','rate','delay','flip','method','full_pct','repeat_pct','quiet_pct']);
 for i,(mode,c) in enumerate(cases):
  for j,arm in enumerate(ha):
   for k,method in enumerate(['no_aging','aging']):w.writerow([mode,c,*arm,method,*h[i,:,j,k]])
primary=[j for j,x in enumerate(ha) if x[0] in [.25,.1]]
bs=np.random.default_rng(20261228).integers(64,size=(1000,64));b=[]
for idx in bs:
 a=relative(ho[:,:,idx],hb[:,:,idx]);b.append(np.nanmean(a,axis=0)[:,primary].mean(1))
b=np.stack(b);ci=np.quantile(b,[.025,.975],axis=0).transpose(2,1,0)
print('selected',sel,'diagnostic',d,'parameters',params.tolist());print('calibrated candidates:')
for k,opt in enumerate(cands):print(k,opt,'passed',cp[:,k].sum(),'full',cm[0,:,k].mean(),'repeat',cm[1,:,k].mean(),'worst',cw[:,k].max())
print('HOLDOUT primary avg, worst, pass and bootstrap CIs:')
for k in range(2):print(k,hm[:,primary,k].mean(1),hw[primary,k].max(),hp[primary,k].sum(),ci[k].tolist())
print('holdout rows:')
for j,arm in enumerate(ha):
 if arm[0] not in [.25,.1]:continue
 print(arm,'old',hm[:,j,0],hw[j,0],hp[j,0],'new',hm[:,j,1],hw[j,1],hp[j,1])
