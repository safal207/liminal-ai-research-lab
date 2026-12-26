from __future__ import annotations
import csv, hashlib, json, pathlib, sys, time, zipfile, math
from collections import defaultdict
import numpy as np
from scipy.signal import lfilter
from model_reader import parse_torch_weights,logits_for_segment,softmax
P=pathlib.Path(__file__).parent
PREV=[17659,33609,45406,69643,95022]; TMAX=111540
CP=list(range(900,905)); GRID=[.34,.42,.50,.58,.66]; V=66; EARLY=128; BLEND=.60; PRIOR=8; CAP=4
OLD=4608; rng=np.random.default_rng(170001)
def build_slots():
 gaps=[]; a=0
 for s in sorted(PREV)+[TMAX]:
  gaps.extend([(x,x+5000) for x in range(a,s-4999,5000)])
  a=s+OLD
 rng=np.random.default_rng(170001)
 ix=rng.permutation(len(gaps))[:12]
 out=[]
 for i,j in enumerate(ix):
  a,b=gaps[j]; lens=rng.integers(1344,1665,size=3).tolist()
  out.append(dict(stream=i,split='cal' if i<4 else 'holdout',offset=int(a),lengths=lens))
 assert len(out)==12
 for row in out:
  s=row['offset'];e=s+sum(row['lengths'])
  assert e<=TMAX and not any(s<o+OLD and e>o for o in PREV)
 assert all(x['offset']+sum(x['lengths'])<=y['offset'] or y['offset']+sum(y['lengths'])<=x['offset'] for i,x in enumerate(out) for y in out[i+1:])
 return out
def prepare(archive,raw):
 z=zipfile.ZipFile(archive); info=json.loads(z.read('dataset.json'))
 assert hashlib.sha256(raw).hexdigest()==info['sha256']
 text=raw.decode()[sum(info['splits'][:2]):]
 assert len(text)==TMAX
 chars=info['chars'];stoi={c:i for i,c in enumerate(chars)}
 enc=lambda s: np.array([stoi[c] for c in s],dtype=np.int16)
 return z,stoi,text,enc
def sequences(row,text,enc):
 a=row['offset'];l=row['lengths']; chunks=[text[a+sum(l[:j]):a+sum(l[:j+1])] for j in range(3)]
 return {'ABA':enc(chunks[0]+chunks[1][::-1]+chunks[2]),'ABC':enc(chunks[0]+chunks[1][::-1]+chunks[2].swapcase()),'AAA':enc(''.join(chunks))}
def charge(x,prev,prv):
 return (int(prv)*V+int(prev))*V+int(x)
class Cache:
 def __init__(self): self.ng=defaultdict(int);self.tot=defaultdict(int)
 def predict(self,x,p,q):
  k=int(q)*V+int(p);n=self.tot.get(k,0);count=self.ng.get(k*V+int(x),0)
  return (count+1./V)/(n+1.), BLEND*n/(n+PRIOR)
 def update(self,x,p,q):
  k=int(q)*V+int(p);self.tot[k]+=1;self.ng[k*V+int(x)]+=1
def cache_stream(seq,lengths,kind,scenario,tau=None):
 caches=[Cache() for _ in range(CAP)]
 profile=np.zeros((CAP,V*V),dtype=np.int32); unig=np.zeros((CAP,V),dtype=np.int32)
 last=np.full(CAP,-1,dtype=np.int32); exists=1; last[0]=0
 cur=0;revision=0;prev=prv=0;hist=np.r_[0,seq[:-1]].astype(int)*V+seq.astype(int)
 bounds=np.cumsum(lengths)[:-1].tolist()
 n=len(seq);cp=np.empty(n);blend=np.empty(n);slot=np.empty(n,np.int16);switches=np.zeros(n,bool)
 creations=1;evictions=0;reuses=0
 for t,x in enumerate(seq):
  old=cur
  if kind=='reset' and t in bounds:
   caches[0]=Cache();revision+=1;switches[t]=True
  elif kind=='periodic' and t>0 and t%512==0:
   caches[0]=Cache();revision+=1;switches[t]=True
  elif kind=='keyed' and t in bounds:
   cur=1 if t==bounds[0] else (0 if scenario=='ABA' else (2 if scenario=='ABC' else 0))
   if scenario=='AAA':cur=0
  elif kind=='router' and t>=128 and t%64==0:
   rb=np.bincount(hist[t-128:t],minlength=V*V).astype(float); ru=np.bincount(seq[t-128:t],minlength=V).astype(float)
   bp=profile[:exists].astype(float); up=unig[:exists].astype(float)
   scores=.8*(np.sqrt(bp)@np.sqrt(rb))/np.sqrt(np.maximum(1,bp.sum(1))*rb.sum())+.2*(np.sqrt(up)@np.sqrt(ru))/np.sqrt(np.maximum(1,up.sum(1))*ru.sum())
   best=int(np.argmax(scores))
   if scores[best]<tau:
    if exists<CAP:cur=exists;exists+=1;creations+=1
    else:cur=int(np.argmin(last));evictions+=1
    caches[cur]=Cache();profile[cur]=rb.astype(np.int32);unig[cur]=ru.astype(np.int32);switches[t]=True;revision+=1
   else:
    cur=best
    if cur!=old:reuses+=1
   last[cur]=t
  if cur!=old:switches[t]=True
  slot[t]=cur
  cp[t],blend[t]=caches[cur].predict(x,prev,prv)
  caches[cur].update(x,prev,prv)
  if kind=='router':profile[cur,hist[t]]+=1;unig[cur,int(x)]+=1;last[cur]=t
  prv,prev=prev,int(x)
 return cp,blend,slot,switches,dict(created=creations,evicted=evictions,reuses=reuses,switches=int(switches.sum()),stored_trigrams=sum(len(c.ng) for c in caches),stored_prefixes=sum(len(c.tot) for c in caches))
def losses(base,cp,blend,switches,gate):
 mix=base*(1-blend)+cp*blend
 if not gate:return -np.log(mix),np.ones_like(base)
 advantage=np.log(mix/base);lagged=np.zeros_like(base)
 boundaries=np.r_[0,np.flatnonzero(switches[1:])+1,len(cp)]
 for a,b in zip(boundaries[:-1],boundaries[1:]):
  ema=lfilter([.05],[1,-.95],advantage[:,a:b],axis=-1)
  if b-a>1:lagged[:,a+1:b]=ema[:,:-1]
 g=np.clip(lagged/.05,0,1)
 return -np.log(base*(1-g)+mix*g),g
def metrics(a,lens):
 b1,b2=np.cumsum(lens)[:2]
 return {'overall':a.mean(1),'A1':a[:,:b1].mean(1),'B_early':a[:,b1:b1+EARLY].mean(1),'B_late':a[:,b2-EARLY:b2].mean(1),'B_all':a[:,b1:b2].mean(1),'return_early':a[:,b2:b2+EARLY].mean(1),'return_late':a[:,-EARLY:].mean(1),'return_all':a[:,b2:].mean(1)}
def get_probs(cache_dir,row,seqs,weights):
 out={}
 for scenario,seq in seqs.items():
  file=cache_dir/f"stream{row['stream']}_{scenario}.npy"
  if file.exists():out[scenario]=np.load(file);continue
  start=time.perf_counter();q=[]
  for w in weights:
   logits,_,_=logits_for_segment(w,seq,0)
   q.append(softmax(logits)[np.arange(len(seq)),seq])
  out[scenario]=np.array(q).clip(1e-12)
  np.save(file,out[scenario])
  print('prob',row['stream'],scenario,round(time.perf_counter()-start,2),flush=True)
 return out
def eval_stream(row,seqs,probs,taus,outdir,split):
 rows=[];raw={};lens=row['lengths']
 for scenario,seq in seqs.items():
  base=probs[scenario];arms={'base':(-np.log(base),np.zeros_like(base),np.zeros(len(seq),np.int16),{})}
  for kind in ['global','periodic','reset','keyed']+['router']*len(taus):
   tau=taus.pop(0) if kind=='router' else None # list copy passed per scenario
   cp,bl,slots,sw,md=cache_stream(seq,lens,kind,scenario,tau);name=kind if tau is None else f'router_{tau:.2f}'
   for gate in ([False,True] if kind in ('global','router') else [False]):
    loss,g=losses(base,cp,bl,sw,gate);arms[name+('_gate' if gate else '')]=(loss,g,slots,md)
  # Restore tau list for subsequent paired counterfactual via saved config outside.
  taus=[float(k.split('_')[1]) for k in arms if k.startswith('router_') and not k.endswith('_gate')]
  for name,(loss,g,slots,md) in arms.items():
   met=metrics(loss,lens)
   for i,seed in enumerate(CP):
    rows.append(dict(stream=row['stream'],split=split,seed=seed,scenario=scenario,arm=name,gate_mean=float(g[i].mean()),**{k:float(v[i]) for k,v in met.items()},**md))
   raw[f'{scenario}__{name}__loss']=loss.astype(np.float32)
   raw[f'{scenario}__{name}__slots']=slots
   raw[f'{scenario}__{name}__gate']=g.astype(np.float32)
 np.savez_compressed(outdir/f'stream_{row["stream"]}_raw.npz',**raw)
 return rows
def contrasts(rows,arm):
 table={(r['stream'],r['seed'],r['scenario'],r['arm']):r for r in rows}
 streams=sorted({r['stream'] for r in rows})
 pairs=[('primary','ABA','return_early','reset'),('B_guard','ABA','B_early','reset'),('C_guard','ABC','return_early','reset'),('stable_guard','AAA','overall','global'),('base_guard','ABA','overall','base'),('global_gate_recurrence','ABA','return_early','global_gate'),('global_gate_new','ABC','return_early','global_gate')]
 ans={}
 for k,sc,m,ref in pairs:
  d=[np.mean([table[s,seed,sc,arm][m]-table[s,seed,sc,ref][m] for seed in CP]) for s in streams]
  ans[k]={'mean':float(np.mean(d)),'by_stream':list(map(float,d)),'improved':sum(bool(x<0) for x in d)}
 return ans
def main():
 ap=pathlib.Path(sys.argv[1]);raw=(P/'corpus.txt').read_bytes(); z,stoi,text,enc=prepare(ap,raw)
 rowspec=build_slots(); (P/'split_manifest.json').write_text(json.dumps(rowspec,indent=2))
 w=[parse_torch_weights(z,s)['state'] for s in CP]; cache=P/'prob_cache';cache.mkdir(exist_ok=True)
 out=P/'results';out.mkdir(exist_ok=True)
 rows=[]
 for split in ['cal','holdout']:
  if split=='cal':taus=GRID
  else:
   cal={f'{tau:.2f}':contrasts(rows,f'router_{tau:.2f}_gate') for tau in GRID}
   def score(t):
    m=cal[t];return m['primary']['mean']+2*sum(max(0,m[k]['mean']-.025) for k in ['B_guard','C_guard','stable_guard','base_guard'])
   winner=min(cal,key=lambda t:(score(t),float(t)))
   taus=[float(winner)]
   (out/'calibration.json').write_text(json.dumps(dict(selection=winner,score={t:score(t) for t in cal},contrasts=cal),indent=2))
   print('FROZEN CALIBRATION WINNER',winner,flush=True)
  stage=[]
  for row in [r for r in rowspec if r['split']==split]:
   seqs=sequences(row,text,enc);probs=get_probs(cache,row,seqs,w)
   stage+=eval_stream(row,seqs,probs,list(taus),out,split)
   print('completed',row['stream'],split,flush=True)
  rows+=stage
  fields=sorted({k for r in rows for k in r})
  with open(out/'per_seed.csv','w') as f:
   writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 hold=[r for r in rows if r['split']=='holdout']; arm=f'router_{winner}_gate';res=contrasts(hold,arm)
 verdict=dict(primary=res['primary']['mean']<=-.05 and res['primary']['improved']>=6,guardrails={k:res[k]['mean']<=.025 for k in ['B_guard','C_guard','stable_guard','base_guard']})
 verdict['pass']=verdict['primary'] and all(verdict['guardrails'].values())
 table={}
 for sc in ['ABA','ABC','AAA']:
  table[sc]={}
  for name in sorted({r['arm'] for r in hold}):
   rs=[r for r in hold if r['scenario']==sc and r['arm']==name]
   table[sc][name]={k:float(np.mean([r[k] for r in rs])) for k in ['overall','B_early','return_early','return_late','return_all','gate_mean']}
 (out/'summary.json').write_text(json.dumps(dict(winner=winner,contrasts=res,verdict=verdict,table=table),indent=2))
 print(json.dumps(dict(winner=winner,contrasts=res,verdict=verdict,table=table),indent=2))
if __name__=='__main__':main()
