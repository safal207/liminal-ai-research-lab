"""Fresh, post-hoc follow-up on phase 142. See FOLLOWUP.md."""
from concurrent.futures import ProcessPoolExecutor
import argparse, numpy as np,pandas as pd
from experiments.train014 import OUT,digest
from experiments import exp013 as old,edges014 as ed,tiny014 as tiny

SHIFTS=('plus12','minus7','ramp','noise2','reverse_bias')
GAPS=(40,100,160,240)

def data(s):
    if s.startswith('gap'):
        span=int(s[3:])
        y,x,r,v=old.environment('shared',152,24)
        yi,xi,_,_=old.environment('individual',152,24)
        t=slice(160,160+span)
        y[t]=yi[t]; x[t]=xi[t]
        return y,x,r,v,160+span
    if s=='reverse_bias':
        y,x,r,v=old.environment('biased',142,24)
        x[:,:,:4]-=16
    elif s in ('plus12','minus7','ramp'):
        y,x,r,v=old.environment('stable',142,24)
        off={'plus12':12,'minus7':-7,'ramp':np.linspace(0,12,480)[:,None,None]}[s]
        x+=off; y+=off
    else:
        y,x,r,v=ed.episode(s,142,24)
    return y,x,r,v,None

def recenter(f):
    v=f.copy()
    # Mean of peer measurements is already in units of 3 in channel 1.
    peer=f[...,1:,1].mean(axis=-1,dtype=np.float64)
    history=peer.cumsum(0)/np.arange(1,len(f)+1)[:,None,None]
    v[...,1]=f[...,1].astype(np.float64)-history[...,None]
    return v

def task(s):
    y,x,rep,v,back=data(s)
    bank,est,f=ed.stream(x,rep)
    assert np.all(v.sum(0)==48)
    c=recenter(f)
    if s=='stable':
        shifted=f.copy(); shifted[...,1]+=4
        np.testing.assert_allclose(c,recenter(shifted),atol=2e-6,rtol=0.)
        np.testing.assert_array_equal(recenter(f[:27]),c[:27])
    errs={k:(a-y)**2 for k,a in [('raw',x),('both',est['both']),('sleep',est['sleep']),
                                 ('provenance',bank[...,4]),('current',est['current'])]}
    with np.load(OUT/'weights.npz',allow_pickle=False) as archive:
        for name in ('centered','hybrid','transformer'):
            X=(c if name=='centered' else f).reshape(-1,5,10)
            key='transformer' if name=='transformer' else 'hybrid'
            if key=='transformer': X[...,8:]=0
            err=np.zeros_like(y)
            for init in tiny.INITS:
                p={n:archive[f'{key}_{init}_{n}'] for n in tiny.init(init)}
                pred=x+tiny.infer(X,p).reshape(x.shape)
                err+=(pred-y)**2/len(tiny.INITS)
            errs[name]=err
    rows=[]
    for name,e in errs.items():
        assert np.isfinite(e).all()
        a=e.mean(2)
        for i in range(24):
            b=a[:,i]
            row=dict(scenario=s,config=name,seed=i,mse=b.mean(),post=b[240:].mean(),
                     shock16=b[240:256].mean(),late=b[-64:].mean())
            if back is not None:
                row.update(split16=b[160:176].mean(),return16=b[back:back+16].mean())
            rows.append(row)
    print('Follow-up',s,flush=True)
    return rows

def report(df):
    g=df.groupby(['scenario','config']).mean(numeric_only=True).drop(columns='seed')
    g.to_csv(OUT/'follow_summary.csv')
    p=g.mse.unstack()
    normal=p.loc[list(old.SCENARIOS)]
    print(p.round(5).to_string())
    print('Macro',normal.div(normal.raw,axis=0).mean().to_dict())
    print('Shock',g.loc['shared_to_individual'].round(4).to_string())
    rng=np.random.default_rng(14015)
    records=[]
    def record(label,num,den,boot_a,boot_b):
        low,high=np.quantile(100*(boot_a/boot_b-1),[.025,.975])
        records.append(dict(contrast=label,relative_pct=100*(num/den-1),low=low,high=high))
    draw=rng.integers(24,size=(6000,12,24))
    def arr(name):
        return df[df.config==name].pivot(index='scenario',columns='seed',values='mse').loc[list(old.SCENARIOS)].to_numpy()
    def boot(x):
        return x[np.arange(12)[None,:,None],draw].mean(2)
    raw=boot(arr('raw'))
    macro=normal.div(normal.raw,axis=0).mean()
    for a,b in [('hybrid','transformer'),('centered','hybrid'),('both','sleep')]:
        record('macro '+a+' vs '+b,macro[a],macro[b],(boot(arr(a))/raw).mean(1),(boot(arr(b))/raw).mean(1))
    for span in GAPS:
        sub=df[df.scenario=='gap'+str(span)]
        ix=rng.integers(24,size=(6000,24))
        for win in ('split16','return16','mse','late'):
            wide=sub.pivot(index='seed',columns='config',values=win)
            x=wide.both.to_numpy(); y=wide.sleep.to_numpy()
            record(str(span)+' '+win+' both vs sleep',x.mean(),y.mean(),x[ix].mean(1),y[ix].mean(1))
    pd.DataFrame(records).to_csv(OUT/'follow_contrasts.csv',index=False)
    print(pd.DataFrame(records).round(5).to_string(index=False))
    assert len(df)==21*8*24 and not df.duplicated(['scenario','config','seed']).any()
    print('PASS',len(df),'rows. Constant-offset relative drift',
          (p.loc[['plus12','minus7'],'centered']/p.loc['stable','centered']-1).to_dict())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    files=['experiments/follow014.py','results/exp014/FOLLOWUP.md','results/exp014/weights.npz']
    (OUT/'follow_sha256.txt').write_bytes(''.join(f'{digest(p)}  {p}\n' for p in files).encode())
    scenarios=old.SCENARIOS+SHIFTS+tuple('gap'+str(d) for d in GAPS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        df=pd.DataFrame([r for run in pool.map(task,scenarios) for r in run])
    df.to_csv(OUT/'follow_seeds.csv',index=False)
    report(df)
