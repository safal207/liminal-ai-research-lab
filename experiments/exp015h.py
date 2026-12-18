"""Frozen synthetic EXP-015H protocol; run python exp015h.py [--self-test]."""
import argparse
import csv
from pathlib import Path
import numpy as np

METHODS = ('fixed_ema','fixed_quorum','local','local_field','guarded_field')
SCENARIOS = ('stable','switch','gaps','drift','isolated','correlated')
METRICS = ('all','observed','unobserved','switch16','contaminated')

def simulate(scenario, seeds, steps=1200):
    scenario_id = SCENARIOS.index(scenario)
    n, k = len(seeds), 8
    rngs = [np.random.default_rng(np.random.SeedSequence([seed, scenario_id])) for seed in seeds]
    labels = np.stack([r.normal(size=steps) for r in rngs], axis=1)
    z = np.stack([r.normal(size=(steps,k)) for r in rngs], axis=1)
    seen = np.stack([r.random((steps,k)) >= (.65 if scenario == 'gaps' else .15) for r in rngs],axis=1)
    spike = np.zeros_like(z)
    if scenario == 'isolated':
        spike = np.stack([8*r.normal(size=(steps,k))*(r.random((steps,k))<.03) for r in rngs],axis=1)
    if scenario == 'correlated':
        for j,r in enumerate(rngs):
            event = r.random(steps)<.05
            chosen = np.argsort(r.random((steps,k)),axis=1)<6
            spike[:,j] = 8*r.normal(size=(steps,1))*event[:,None]*chosen
    a = np.ones((len(METHODS),n,k))
    fast, slow, trend = np.ones((n,k)), np.ones((n,k)), np.zeros((n,k))
    sums = np.zeros((len(METRICS),len(METHODS),n)); ct = np.zeros((len(METRICS),n),int)
    gate_count = np.zeros((3,2),int); seen_count = np.zeros(2,int)
    for t in range(steps):
        phase = 0 if scenario=='stable' else t//120 % 2
        sigma = np.where(np.arange(k)%2==phase,.4,1.8)
        if scenario=='drift':
            sigma=.4+1.4*(1+np.sin(t/70+np.arange(k)*np.pi))/2
        y = labels[t,:,None]
        x = y+z[t]*sigma+spike[t]
        m = seen[t]
        n_seen = m.sum(axis=1)
        w = m/(a+.01)
        pred = (w*x).sum(axis=2)/np.maximum(w.sum(axis=2),1e-12)
        # No label-dependent operation occurs before the prediction above.
        residual = x-y
        err = residual**2
        loss=(pred-y.T)**2
        contamination=((spike[t]!=0)&m).any(axis=1)
        onset=scenario in ('switch','gaps','isolated','correlated') and t>=120 and t%120<16
        selector=np.stack([np.ones(n,bool),n_seen>0,n_seen==0,np.full(n,onset),contamination])
        if t>=100:
            sums += selector[:,None,:]*loss
            ct += selector
        ratio=err/(a[1]+.1)
        trend=np.where(m,.8*trend+.2*np.clip(ratio-1,-1,3),trend)
        quorum=((trend>.5)&m).sum(1,keepdims=True)>=2
        # The local witness detector shares only fixed-rate residual summaries.
        fast=np.where(m,.70*fast+.30*err,fast); slow=np.where(m,.97*slow+.03*err,slow)
        local=np.abs(np.log((fast+.1)/(slow+.1)))>.55
        witness=local&m
        field=witness.sum(1,keepdims=True)-witness>=2
        denominator=np.maximum(n_seen,1)
        sign=np.abs((np.sign(residual)*m).sum(1))/denominator
        amplitude=(np.abs(residual)/np.sqrt(a[0]+.1)*m).sum(1)/denominator
        veto=(sign>=.75)&(amplitude>=2)
        if t>=100:
            for j,rows in enumerate((~contamination,contamination)):
                seen_count[j]+=m[rows].sum()
                for i,arr in enumerate((quorum&m,field&m,field&m&~veto[:,None])):
                    gate_count[i,j]+=arr[rows].sum()
        local_protect=(err/(a[0]+.1)>9)&~local
        rlocal=np.where(local,.33,np.where(local_protect,.02,.15))
        rates=np.stack([np.full_like(err,.15),np.where(quorum,.5,np.where(ratio>9,.02,.15)),rlocal,
                        np.where(field,np.maximum(rlocal,.5),rlocal),
                        np.where(field&~veto[:,None],np.maximum(rlocal,.5),rlocal)])
        a=np.where(m,a+rates*(err-a),a)
    return sums,ct,gate_count,seen_count

def save(directory):
    directory.mkdir(parents=True,exist_ok=True)
    seeds=list(range(78000,78160))
    boot=np.random.default_rng(991).integers(len(seeds),size=(4000,len(seeds)))
    with (directory/'summary.csv').open('w',newline='') as f, (directory/'trajectory.csv').open('w',newline='') as tf, (directory/'gates.csv').open('w',newline='') as gf:
        wr=csv.writer(f); tr=csv.writer(tf); gw=csv.writer(gf)
        wr.writerow(['scenario','metric','method','baseline','steps','mse','baseline_mse','relative_gain_pct','ci_low_pct','ci_high_pct'])
        tr.writerow(['scenario','seed','metric','steps',*METHODS]); gw.writerow(['scenario','condition','gate','open','observed_channel_steps'])
        for s in SCENARIOS:
            sums,ct,gates,seen=simulate(s,seeds)
            for i,gate in enumerate(('fixed_quorum','field','guarded_field')):
                for j,condition in enumerate(('clean','contaminated')):
                    gw.writerow([s,condition,gate,gates[i,j],seen[j]])
            for h,metric in enumerate(METRICS):
                d=ct[h].sum()
                for j,seed in enumerate(seeds):
                    tr.writerow([s,seed,metric,ct[h,j],*sums[h,:,j]])
                if not d: continue
                for a,method in enumerate(METHODS):
                    for b in (0,1,2):
                        if a==b: continue
                        x,y=sums[h,a],sums[h,b]
                        gain=100*(1-x.sum()/y.sum())
                        xb,yb=x[boot].sum(1),y[boot].sum(1)
                        ci=np.quantile(100*(1-xb[yb>0]/yb[yb>0]),[.025,.975])
                        wr.writerow([s,metric,method,METHODS[b],d,x.sum()/d,y.sum()/d,gain,*ci])

def self_test():
    for s in SCENARIOS:
        a=simulate(s,[32,33],steps=221)
        b=simulate(s,[32,33],steps=221)
        assert all(np.array_equal(x,y) for x,y in zip(a,b))
        sums,ct,gates,seen=a
        assert np.isfinite(sums).all() and (sums>=0).all()
        assert np.all(ct[0]==ct[1]+ct[2])
        assert np.allclose(sums[0],sums[1]+sums[2])
        assert np.all(sums[2]==sums[2,0])
        assert (gates<=seen).all() and (gates[2]<=gates[1]).all()
    print('self-test PASS: six scenarios, deterministic, denominators, identical missing fallback, gate ordering')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--out',type=Path,default=Path('exp015h-output'))
    args=parser.parse_args()
    self_test() if args.self_test else save(args.out)
