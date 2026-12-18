"""Frozen held-out benchmark. From repository root: python -m experiments.exp014"""
from pathlib import Path
import numpy as np,pandas as pd, json, hashlib, argparse
from concurrent.futures import ProcessPoolExecutor
from experiments import exp013 as old, edges014 as ed, tiny014 as tiny
from experiments.train014 import regress, digest, OUT

def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def one_scenario(spec):
    s,ids,out=spec
    m=24
    y,x,rep,v=ed.episode(s,141,m)
    assert np.all(v.sum(0)==48)
    fb=np.where(v,y,np.nan)
    bank,est,features=ed.stream(x,rep)
    signature=dict(x=fingerprint(x),features=fingerprint(features),mask=fingerprint(v))
    pred={'raw':x,'shrink09':.9*x,'graph':bank[...,2],'graph_ema':bank[...,3],
          'provenance':bank[...,4],'prov_ema':bank[...,5],**est}
    pred['verified']=ed.calibrate(est['both'],fb)
    pred['raw_verified']=ed.calibrate(x,fb)
    oldp,g=old.predict({True:bank},fb,ids)
    for j,key in enumerate(ids):
        pred[key]=oldp[:,j]
    rows=[]; curves=[]; by_init=[]
    windows={'post':(240,480),'late':(416,480),'shock16':(240,256),'shock_next48':(256,304),
             'shock_rest':(304,480)}
    for t in (0,160,320):
        for suffix,lo,hi in [('start',0,16),('next',16,64),('rest',64,160)]:
            windows['t'+str(t)+'_'+suffix]=(t+lo,t+hi)
    def score(key,err,label=None):
        assert np.isfinite(err).all()
        dest=rows if label is None else by_init
        per=err.mean(2)
        loss=per.mean(0)
        uv=(err*(~v)).sum((0,2))/(432*32)
        metrics={k:per[a:b].mean(0) for k,(a,b) in windows.items()}
        for i in range(m):
            entry=dict(scenario=s,config=key,seed=i,mse=loss[i],unverified=uv[i],
                       **{k:arr[i] for k,arr in metrics.items()})
            if label is not None: entry['init']=label
            dest.append(entry)
        if label is None and s in ('shared','shared_to_individual','return','blind3'):
            for t,avg in enumerate(per.mean(1)):
                curves.append(dict(scenario=s,config=key,tick=t,mse=avg))
    X=features.reshape(-1,5,10)
    with np.load(out/'weights.npz',allow_pickle=False) as archive:
        pred['ridge']=x+(regress(X)@archive['ridge']).reshape(x.shape)
        for key,a in pred.items():
            score(key,(a-y)**2)
            if key not in ids+['verified','raw_verified']:
                signature[key]=fingerprint(a)
        for key in ('hybrid','transformer'):
            if key=='transformer':
                X=X.copy(); X[...,8:]=0
            err=np.zeros_like(y)
            for init in tiny.INITS:
                p={name:archive[f'{key}_{init}_{name}'] for name in tiny.init(init)}
                a=x+tiny.infer(X,p).reshape(x.shape)
                signature[key+str(init)]=fingerprint(a)
                e=(a-y)**2
                score(key,e,init)
                err+=e/len(tiny.INITS)
            score(key,err)
    print('Scored',s,len(rows),'paired rows',flush=True)
    return rows,curves,by_init,signature

def evaluate(workers=1,out=OUT):
    lock=json.loads((out/'decision.json').read_text(encoding='utf-8'))
    assert all(digest(key)==v for key,v in lock['hashes'].items()),'Source or training artifacts changed'
    ids=lock['ids']+['A22']
    files=list(lock['hashes'])+[out/'decision.json','experiments/exp014.py','experiments/stats014.py']
    (out/'frozen_sha256.txt').write_bytes(''.join(f'{digest(p)}  {Path(p).as_posix()}\n' for p in files).encode())
    tasks=[(s,ids,out) for s in old.SCENARIOS+ed.PROBES]
    if workers>1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results=list(pool.map(one_scenario,tasks))
    else: results=list(map(one_scenario,tasks))
    sig={t[0]:r[3] for t,r in zip(tasks,results)}
    assert sig['blind3']==sig['shared']
    print('PASS twin sensors, masks, all label-free predictions byte-identical',flush=True)
    (out/'twins.json').write_text(json.dumps({s:sig[s] for s in ('shared','blind3')},indent=2)+'\n')
    for j,name in enumerate(('per_seed','curves','per_init')):
        df=pd.DataFrame([row for result in results for row in result[j]])
        if j==0:
            assert not df.duplicated(['scenario','config','seed']).any()
            assert len(df)==16*24*23,(len(df),df.config.unique())
            assert (df.groupby(['scenario','config']).size()==24).all()
        if j==2: assert len(df)==16*24*3*2
        assert np.isfinite(df.select_dtypes('number')).all().all()
        df.to_csv(out/(name+'.csv'),index=False)
    from experiments.stats014 import analyse
    analyse(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    evaluate(parser.parse_args().workers)
