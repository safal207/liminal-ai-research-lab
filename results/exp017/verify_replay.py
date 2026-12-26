"""Reproduce all reported NLL arrays and routing decisions from exact cached model probabilities."""
import csv, json, pathlib,tempfile,hashlib,sys
import numpy as np
from exp017 import P,build_slots,prepare,sequences,eval_stream,cache_stream,losses,GRID
p=pathlib.Path(__file__).parent
rowspec=json.loads((p/'split_manifest.json').read_text())
assert rowspec==build_slots()
result=p/'results';inputs=p/'replay_inputs';inputs.mkdir(exist_ok=True)
winner=float(json.loads((result/'calibration.json').read_text())['selection'])
if '--make-inputs' in sys.argv:
 a=p.parent/'liminal_inputs/LIMINAL-MiniGPT-01-Baselines.zip'
 _,stoi,text,enc=prepare(a,(p/'corpus.txt').read_bytes())
 for row in rowspec:
  seqs=sequences(row,text,enc)
  np.savez_compressed(inputs/f'stream_{row["stream"]}.npz',**{f'{k}_sequence':v for k,v in seqs.items()},**{f'{k}_base':np.load(p/'prob_cache'/f'stream{row["stream"]}_{k}.npy') for k in seqs})
# Full raw output replay and exact np.ndarray equality. SHA of each deterministic npz recorded separately.
original=list(csv.DictReader((result/'per_seed.csv').read_text().splitlines()));lookup={(int(r['stream']),int(r['seed']),r['scenario'],r['arm']):r for r in original}
receipt=result/'replay_verification.json'
expected={x['stream']:x for x in json.loads(receipt.read_text())['streams']} if receipt.exists() else {}
rows=0;arrays=0;maxdelta=0.;verified=[]
with tempfile.TemporaryDirectory() as td:
 for row in rowspec:
  r=row['stream'];split=row['split']; data=np.load(inputs/f'stream_{r}.npz')
  seqs={k:data[f'{k}_sequence'] for k in ('ABA','ABC','AAA')};probs={k:data[f'{k}_base'] for k in seqs}
  # Causality canary: alter future chars and future frozen model probabilities.
  seq=seqs['ABA'];cut=row['lengths'][0]+19; altered=seq.copy();altered[cut:]=(altered[cut:]+1)%66
  a,b,s,sw,_=cache_stream(seq,row['lengths'],'router','ABA',winner)
  aa,bb,ss,ssw,_=cache_stream(altered,row['lengths'],'router','ABA',winner)
  assert np.array_equal(a[:cut],aa[:cut]) and np.array_equal(b[:cut],bb[:cut]) and np.array_equal(s[:cut],ss[:cut])
  base=probs['ABA'];new=base.copy();new[:,cut:]*=.5
  l,g=losses(base,a,b,sw,True);ll,gg=losses(new,aa,bb,ssw,True)
  assert np.array_equal(l[:,:cut],ll[:,:cut]); assert np.array_equal(g[:,:cut],gg[:,:cut])
  rr=eval_stream(row,seqs,probs,list(GRID) if split=='cal' else [winner],pathlib.Path(td),split)
  for rec in rr:
   old=lookup[rec['stream'],rec['seed'],rec['scenario'],rec['arm']]
   for k,v in rec.items():
    if isinstance(v,float):maxdelta=max(maxdelta,abs(float(old[k])-v));assert abs(float(old[k])-v)<1e-10
    else:assert str(v)==old[k]
   rows+=1
  rebuilt=pathlib.Path(td)/f'stream_{r}_raw.npz'
  prior=result/f'stream_{r}_raw.npz';checksum=hashlib.sha256(rebuilt.read_bytes()).hexdigest()
  if r in expected:
   assert checksum==expected[r]['raw_sha256'], (r,checksum,expected[r]['raw_sha256'])
   assert hashlib.sha256((inputs/f'stream_{r}.npz').read_bytes()).hexdigest()==expected[r]['input_sha256']
  if prior.exists():
   x=np.load(prior);y=np.load(rebuilt)
   assert set(x.files)==set(y.files)
   for k in x.files:assert np.array_equal(x[k],y[k]);arrays+=1
   assert checksum==hashlib.sha256(prior.read_bytes()).hexdigest()
  else:
   assert r in expected, 'no independent raw archive or signed hash manifest'
   arrays+=len(np.load(rebuilt).files)
  verified.append({'stream':r,'raw_sha256':checksum,'input_sha256':hashlib.sha256((inputs/f'stream_{r}.npz').read_bytes()).hexdigest(),'causality_canary':'pass'})
report=dict(verified_streams=len(verified),per_seed_rows=rows,arrays_replayed=arrays,max_metric_delta=maxdelta,streams=verified)
(p/'results'/'replay_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
