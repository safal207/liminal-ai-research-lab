"""Check hashes, paired counts, outputs, intervals and bootstrap-input summaries offline."""
import json, hashlib, io, zipfile
from pathlib import Path
import numpy as np,pandas as pd
from experiments.train014 import OUT,digest
from experiments.exp013 import SCENARIOS
from experiments.plastic014 import VARIANTS
def read(name):
    f=OUT/(name+'.csv')
    if f.exists():return pd.read_csv(f)
    with zipfile.ZipFile(OUT/'rows.zip') as archive:
        return pd.read_csv(io.BytesIO(archive.read(f.name)))
for filename in ('frozen_sha256.txt','follow_sha256.txt','plastic_test_sha256.txt'):
    for line in (OUT/filename).read_text().splitlines():
        sha,name=line.split()
        assert digest(name)==sha,(name,'check line endings')
for f,section in [('decision.json','hashes'),('plastic_lock.json',None)]:
    obj=json.loads((OUT/f).read_text())
    for name,value in (obj[section] if section else obj).items():assert digest(name)==value,name
assert len(set(tuple(sorted(i.items())) for i in json.loads((OUT/'twins.json').read_text()).values()))==1
def check_rows(name,table,count,keys,seed_cols):
    d=read(name)
    assert len(d)==count and not d.duplicated(keys+seed_cols).any()
    assert np.isfinite(d.mse).all()
    target=read(table).set_index(keys).sort_index()
    check=d.groupby(keys).mean(numeric_only=True)[target.columns].sort_index()
    pd.testing.assert_frame_equal(check,target,check_exact=False,atol=1e-10,rtol=1e-10)
    print('PASS',name,len(d),'rows',len(target),'means')
    return d
d=check_rows('per_seed','summary',8832,['scenario','config'],['seed'])
f=check_rows('follow_seeds','follow_summary',4032,['scenario','config'],['seed'])
c=check_rows('plastic_seeds','plastic_summary',5376,['scenario','variant'],['init','seed'])
trained=read('per_init').groupby(['scenario','config','seed']).mse.mean()
np.testing.assert_allclose(trained,d.set_index(['scenario','config','seed']).mse.loc[trained.index],rtol=1e-10)
ratios=d.groupby(['scenario','config']).mse.mean().unstack().loc[list(SCENARIOS)]
est=ratios.div(ratios.raw,axis=0).mean()
np.testing.assert_allclose(est,read('scores').set_index('config').macro[est.index])
p=c.groupby(['scenario','variant','init'])[['mse','raw']].mean()
b=(p.mse/p.raw).unstack(['variant','init']).loc[list(SCENARIOS)].mean().unstack(0)
np.testing.assert_allclose(b,read('plastic_init').set_index('init')[b.columns])
for method in VARIANTS:
    val=read('plastic_contrasts').set_index('variant').loc[method]
    assert abs(val.macro-b[method].mean())<1e-10
    change=100*(b[method].mean()/b['base'].mean()-1)
    assert abs(val.relative_pct-change)<1e-9
print('PASS frozen files, twin hashes, paired runs, fit averages, macro scores')
