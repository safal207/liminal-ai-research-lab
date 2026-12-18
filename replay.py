from experiments import exp013 as old
from pathlib import Path
import numpy as np, pandas as pd, hashlib
root=Path("results/exp013")
for line in (root/"frozen_sha256.txt").read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
old.checks()
dev=old.build_phase(0,12)
d,path=old.search(dev)
del dev
assert path["winner"]=="A22"
h=old.evaluate(old.build_phase(1,24),path["tested"],"holdout",True)
df=pd.concat([d,h])
assert len(df)==5184
ind=['phase','scenario','config']
cols=['mse','post_mse','unverified_mse','gate_mean','zero_gate']
orig=pd.read_csv(root/'exp013_summary.csv').set_index(ind)[cols].sort_index()
new=df.groupby(ind)[cols].mean().sort_index()
assert new.index.equals(orig.index)
np.testing.assert_allclose(new,orig,equal_nan=True,atol=1e-12,rtol=0)
print("Replayed",len(df),"rows, compared",len(orig),"group summaries. Max abs diff", (new-orig).abs().max().max())
p=h.groupby(['scenario','config']).mse.mean().unstack()
print('Macro',p.div(p.raw,axis=0).mean().to_dict())
print('Relative %',100*((p.A22/p.raw).mean()/(p.full/p.raw).mean()-1))
print('A22 beats full',sum(p.A22<p.full),'of',len(p))
