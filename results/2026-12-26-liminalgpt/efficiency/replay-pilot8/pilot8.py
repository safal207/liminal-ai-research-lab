import os,time,csv,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).parent
import ctypes
lib=ctypes.CDLL(str(ROOT.resolve()/'topk.so'))
lib.topk.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.POINTER(ctypes.c_int)]
lib.topk.restype=ctypes.c_int
def native_topk(a,k):
    a=np.ascontiguousarray(a,dtype=np.float32);m,n=a.shape;out=np.empty((m,k),dtype=np.int32)
    assert lib.topk(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),m,n,k,out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))==0
    return out
VERIFY=False
D,R,K=64,16,32
SEEDS=range(500,510)
def normscores(s):
    a=np.exp((s-s.max(axis=1,keepdims=True))/3)
    return a/a.sum(axis=1,keepdims=True)
def dense(q,key,val):
    s=q@key.T
    return s.argmax(axis=1),normscores(s)@val
def routed(q,key,val,cache,compact=False):
    e=(q.reshape(-1,4,16)**2).sum(axis=2)
    order=np.argsort(e,axis=1)[:,::-1];top=np.take_along_axis(e,order,axis=1)/(e.sum(axis=1,keepdims=True)+1e-12)
    masks=np.where(top[:,0]>=.55,1<<order[:,0],np.where(top[:,:2].sum(axis=1)>=.55,(1<<order[:,0])|(1<<order[:,1]),0))
    pred=np.empty(len(q),dtype=int);out=np.empty((len(q),val.shape[1]),np.float32);cost=np.full(len(q),2*D,dtype=int)
    for mask in np.unique(masks):
        ids=np.flatnonzero(masks==mask)
        if mask==0:
            pred[ids],out[ids]=dense(q[ids],key,val);cost[ids]+=len(key)*D;continue
        if compact and int(mask) not in cache:
            parts=[cache[1<<b] for b in range(4) if mask&(1<<b)]
            kk,dims=parts[0]
            coarse=np.ascontiguousarray(q[ids][:,dims])@kk.T
            for kk,dims2 in parts[1:]:
                coarse+=np.ascontiguousarray(q[ids][:,dims2])@kk.T
            dims=np.concatenate([part[1] for part in parts])
        else:
            kk,dims=cache[int(mask)]
            coarse=np.ascontiguousarray(q[ids][:,dims])@kk.T
        cand=native_topk(coarse,K)
        if VERIFY:
            ref=np.argpartition(coarse,-K,axis=1)[:,-K:]
            # In exact ties, equality of selected score multisets is sufficient.
            assert np.allclose(np.sort(np.take_along_axis(coarse,cand,axis=1),axis=1),np.sort(np.take_along_axis(coarse,ref,axis=1),axis=1),rtol=0,atol=0)
        exact=np.einsum('bkd,bd->bk',key[cand],q[ids],optimize=False)
        pred[ids]=cand[np.arange(len(ids)),exact.argmax(axis=1)]
        out[ids]=np.einsum('bk,bkv->bv',normscores(exact),val[cand],optimize=False)
        cost[ids]+=len(key)*len(dims)+K*D
    return pred,out,cost,masks
def eigdesc(c):
    _,v=np.linalg.eigh(c)
    return v[:,::-1]
def fit(orth,seed):
    rng=np.random.default_rng(seed+8600)
    x=rng.normal(0,.15,(6000,D)).astype(np.float32)
    for i,sl in enumerate([slice(0,16),slice(32,48),slice(0,64)]):
        ix=slice(i*2000,(i+1)*2000)
        x[ix,sl]=rng.normal(0,np.sqrt(1+.4**2),x[ix,sl].shape)
    x=x[rng.permutation(len(x))]@orth
    # Second moments through normalized observations, no regime labels retained.
    z=x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-12)
    p=eigdesc(z.T@z)
    u=p[:,:32]; a=z@u
    a=a[(a*a).sum(axis=1)>.80]
    if len(a)<32: return p.astype(np.float32)
    a=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
    init=eigdesc(a.T@a)
    b=init[:,:16]
    for _ in range(8):
        e=((a@b)**2).sum(axis=1)
        w=e>=.5
        if w.sum()<32 or (~w).sum()<32: break
        # Contrast covariance of independently assigned groups
        b=eigdesc(a[w].T@a[w]/w.sum()-a[~w].T@a[~w]/(~w).sum())[:,:16]
    v=eigdesc(b@b.T)
    return np.ascontiguousarray(np.concatenate([u@v,p[:,32:]],axis=1),dtype=np.float32)
def mkcache(k):
    return {1<<b:(np.ascontiguousarray(k[:,b*16:(b+1)*16]),np.arange(b*16,(b+1)*16)) for b in range(4)}
def monitor(orth,seed):
    rng=np.random.default_rng(seed)
    x=rng.normal(0,.15,(600,D)).astype(np.float32)
    for i,sl in enumerate([slice(0,16),slice(32,48),slice(0,64)]):
        ix=slice(i*200,(i+1)*200); x[ix,sl]=rng.normal(0,np.sqrt(1+.4**2),x[ix,sl].shape)
    return x@orth
def frac(x,b):
    return float(((x@b[:,:32])**2).sum()/((x*x).sum()+1e-12))
# Mean per-sample ratio (not total energy ratio dominated by mixed regimes)
def frac(x,b):
    return float((((x@b[:,:32])**2).sum(axis=1)/((x*x).sum(axis=1)+1e-12)).mean())
res=[]
n=32768
for seed in range(700,705):
 rng=np.random.default_rng(seed);a=np.linalg.qr(rng.normal(size=(D,D)))[0].astype(np.float32);b=np.linalg.qr(rng.normal(size=(D,D)))[0].astype(np.float32)
 ts=time.perf_counter_ns();frozen=fit(a,seed);init_fit=(time.perf_counter_ns()-ts)/1e6
 initial=frac(monitor(a,seed+17000),frozen);adaptive=frozen.copy()
 for phase,orth in [('A1',a),('B',b),('A2',a)]:
    pi=['A1','B','A2'].index(phase);m=monitor(orth,seed+18000+pi*100)
    ts=time.perf_counter_ns();score=frac(m,adaptive);monitor_ms=(time.perf_counter_ns()-ts)/1e6
    alert=score<initial-.10; fit_ms=0
    if alert:
        ts=time.perf_counter_ns();adaptive=fit(orth,seed+(pi+1)*100);fit_ms=(time.perf_counter_ns()-ts)/1e6
    key=rng.normal(size=(n,D)).astype(np.float32);val=rng.normal(size=(n,8)).astype(np.float32)
    q=[];targets=[];regimes=[]
    for regime,sl in [('stable',slice(0,16)),('drift',slice(32,48)),('mixed',slice(0,64))]:
        for _ in range(40):
            ix=int(rng.integers(n));x=rng.normal(0,.15,D).astype(np.float32);x[sl]=key[ix,sl]+rng.normal(0,.4,x[sl].shape);q.append(x);targets.append(ix);regimes.append(regime)
    q=np.array(q);targets=np.array(targets);regimes=np.array(regimes)
    k=key@orth;z=q@orth;dp,do=dense(z,k,val)
    projections={};idx_time={}
    for name,p in [('frozen',frozen),('adaptive',adaptive)]:
        ts=time.perf_counter_ns();lk=k@p;cache=mkcache(lk);idx_time[name]=(time.perf_counter_ns()-ts)/1e6
        projections[name]=(p,lk,cache)
    def run(name):
        p,lk,c=projections[name];return routed(z@p,lk,val,c,True)
    outputs={name:run(name) for name in projections}
    times={a:[] for a in ('dense','frozen','adaptive')}
    for j in range(6):
        order=list(times);order=order[j%3:]+order[:j%3]
        for name in order:
            ts=time.perf_counter_ns();dense(z,k,val) if name=='dense' else run(name);times[name].append((time.perf_counter_ns()-ts)/1e6)
    for name,(rp,ro,cost,mask) in outputs.items():
        cost=cost+D*D
        for regime in ('stable','drift','mixed','all'):
            ix=np.ones(len(q),bool) if regime=='all' else regimes==regime
            res.append(dict(seed=seed,phase=phase,method=name,regime=regime,queries=int(ix.sum()),dense_recall=float((dp[ix]==targets[ix]).mean()),routed_recall=float((rp[ix]==targets[ix]).mean()),attention_mse=float(((do[ix]-ro[ix])**2).mean()),cost_ratio=float(cost[ix].mean()/(n*D)),fallback=float((mask[ix]==0).mean()),dense_ms=float(np.median(times['dense'])),route_ms=float(np.median(times[name])),alert=int(alert),monitor_score=score,initial_score=initial,fit_ms=fit_ms if name=='adaptive' else 0,monitor_ms=monitor_ms if name=='adaptive' else 0,index_ms=idx_time[name],init_fit_ms=init_fit))
    print(seed,phase,'alert',alert,round(initial,3),round(score,3),flush=True)
with open(ROOT/'drift_results.csv','w') as f:w=csv.DictWriter(f,fieldnames=res[0]);w.writeheader();w.writerows(res)
for phase in ('A1','B','A2'):
 for name in ('frozen','adaptive'):
  for regime in ('stable','drift','mixed','all'):
    r=[a for a in res if a['phase']==phase and a['method']==name and a['regime']==regime]
    mean=lambda k:float(np.mean([a[k] for a in r]))
    print(phase,name,regime,'dense',round(mean('dense_recall'),4),'recall',round(mean('routed_recall'),4),'saving',round(100*(1-mean('cost_ratio')),2),'mse',round(mean('attention_mse'),5),'time_ms',round(mean('dense_ms'),2),round(mean('route_ms'),2),'fit',round(mean('fit_ms'),2),'monitor',round(mean('monitor_ms'),2),'index',round(mean('index_ms'),2),flush=True)
