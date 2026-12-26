import json,csv,math,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
lines=(ROOT/'run.log').read_text().splitlines(); rows=[json.loads(l[8:]) for l in lines if l.startswith('SUMMARY ')]; cases=[json.loads(l[8:]) for l in lines if l.startswith('PERCASE ')]; assert len(rows)==34 and len(cases)==21
raw=np.load(ROOT/'stress_raw.npz',allow_pickle=False);a=raw['results'];usage=raw['usage'];names=raw['names']; cfg=raw['configs']; assert a.shape==(21,3,64,34) and list(names)==[r[0] for r in rows] and usage.shape==(21,3,64,30)
head=['method','full_pct','repeat_pct','quiet_pct','full_ci_lo','full_ci_hi','repeat_ci_lo','repeat_ci_hi','quiet_ci_lo','quiet_ci_hi','worst_quiet_pct','quiet_violations','full_violations','pass','fast_usage_full_pct','fast_usage_repeat_pct','fast_usage_quiet_pct']
def n(v):return '' if isinstance(v,float) and math.isnan(v) else v
with (ROOT/'summary.csv').open('w',newline='') as f:w=csv.writer(f);w.writerow(head);w.writerows([[n(x) for x in r] for r in rows])
with (ROOT/'per_condition.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['mode','contrast','method','full_pct','repeat_pct','quiet_pct'])
 for mode,contrast,vals in cases:
  for name,v in zip(names,vals):w.writerow([mode,contrast,name,*[n(x) for x in v]])
mean=a.mean(2);delta=100*(mean/mean[:,:,[0]]-1);m=np.nanmean(delta,axis=0).T
assert np.allclose(m,np.array([r[1:4] for r in rows]),rtol=0,atol=1e-10)
assert np.array_equal(a[:,:,:,28:34],np.repeat(a[:,:,:,[0]],6,axis=3),equal_nan=True)
print('PASS: independently recomputed full/repeat/quiet for all 34 and zero-feedback exact equality.')
print('raw arrays',a.shape,usage.shape,'condition rows',len(cases)*34)
for r in rows:print(f'{r[0]:26} full={r[1]:+.3f}% repeat={r[2]:+.3f}% quiet={r[3]:+.3f}% worst={r[10]:+.3f}% fails={r[11]} pass={r[13]}')
