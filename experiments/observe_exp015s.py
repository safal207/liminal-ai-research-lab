"""Read-only binary localization on the EXP-015R cycle or a compatible clock."""
import argparse
import csv
from pathlib import Path
import numpy as np
import exp015r as r
from exp015r import require


def first_failure(passed):
    """Bisect four nested predicates for every target. Four means all passed."""
    require(passed.shape[0]==4 and not (passed[1:] & ~passed[:-1]).any(),"not nested")
    lo = np.zeros(passed.shape[1],int)
    hi = np.full_like(lo,4)
    while np.any(lo<hi):
        live = np.flatnonzero(lo<hi)
        mid = (lo[live]+hi[live])//2
        ok = passed[mid,live]
        lo[live[ok]] = mid[ok]+1
        hi[live[~ok]] = mid[~ok]
    require(np.array_equal(lo,passed.sum(0)),"binary search vs full observer")
    return lo


def others(active):
    return active.sum(1,keepdims=True)>active


def own_test(residual,mask,t,pool,slow):
    # Reconstruct the local window directly from samples, outside the learner.
    valid = mask[t]
    n = np.maximum(1,valid.sum(1))
    sign = np.abs((np.sign(residual[t])*valid).sum(1))/n
    size = (np.abs(residual[t])*valid/np.sqrt(slow+.1)).sum(1)/n
    allowed = valid & (residual[t]**2<=.64) & ~((sign>=.75)&(size>=2))[:,None]
    def moments(a,b):
        obs = mask[a:b]
        return obs.sum(0), (obs*residual[a:b]**2).sum(0)
    def test(width,minimum):
        start = t+1-width
        nr,er = moments(start,t+1)
        no,eo = moments(start-24,start)
        return (nr>=minimum)&(no>=16)&(eo>=1.5*no)&(er<=.20*nr)
    return allowed & np.where(pool[:,None]>=.60,test(2,2),test(8,6))


def observe(seeds,level,detector,clock_type=r.PeerClock,model="adaptive"):
    n = len(seeds)
    x,mask,y,events,worse,better = r.draw(seeds,"cycle",level)
    residual = x-y
    clock = clock_type(seeds,detector,"cycle")
    pair = np.zeros_like(mask)
    certified = np.zeros_like(pair)
    reached = np.zeros_like(pair)
    launched = np.zeros_like(pair)
    reads = {}
    # Clock only receives current feedback. Snapshots are copies.
    for t in range(r.T):
        previous = clock.control.previous.copy()
        prior = clock.was_reliable.copy()
        timer = clock.timer[-1].copy()
        slow = clock.control.slow.copy()
        active,start,_ = clock.update(residual[t],mask[t])
        pair[t] = previous & clock.control.previous
        certified[t] = pair[t] & prior
        reached[t],launched[t] = active[-1],start[-1]
        if 400<=t<800 and (t-400)%40<16:
            # A report can wait zero to three steps and then live eight steps.
            # No onset later than t or earlier than t-10 can supply this lease.
            raw = others(pair[t-10:t+1].any(0))
            memory = others(certified[t-10:t+1].any(0))
            admitted = others(clock.ttl[0]>0)
            local = own_test(residual,mask,t,clock.pool.copy(),slow)
            ready = admitted & local
            require(not (admitted & ~memory).any(),"admission without valid source")
            require(np.array_equal(ready & (timer==0),start[-1]),"observer vs real launch")
            reads[t] = np.stack([raw,memory,admitted,local,ready])
    rows = []
    for t in np.flatnonzero(events[:,0]):
        target = better[t]
        src = worse[t]
        trace = np.stack([reads[u][:,target] for u in range(t,t+16)])
        raw,mem,adm,own,ready = trace.any(0)
        new = launched[t:t+16][:,target].any(0)
        hits = reached[t:t+16][:,target]
        found = hits.any(0)
        require(not (new & ~found).any(),"launch without acceleration")
        gates = np.stack([raw,mem,ready,new])
        stops = np.bincount(first_failure(gates),minlength=5)
        lag = np.where(found,hits.argmax(0),16)
        rows.append(dict(level=level,model=model,step=t,targets=target.sum(),
                         source_pairs=pair[t:t+16].any(0)[src].sum(),
                         source_certified=certified[t:t+16].any(0)[src].sum(),
                         paired=raw.sum(),remembered=mem.sum(),admitted=adm.sum(),
                         local_without_gate=own.sum(),ready=ready.sum(),launched=new.sum(),
                         carried_only=(found & ~new).sum(),reached=found.sum(),mean_lag=lag.mean(),
                         stop_detector=stops[0],stop_memory=stops[1],
                         stop_confirmation=stops[2],stop_timer=stops[3],
                         stop_admission=(mem & ~adm).sum(),
                         stop_local_or_timing=(adm & ~ready).sum()))
    return rows


def write(rows,path):
    with path.open("w",newline="") as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def historical():
    synthetic = np.arange(4)[:,None]<np.arange(5)
    require(np.array_equal(first_failure(synthetic),np.arange(5)),"boundary cases")
    with (r.ARCH/"timeline.csv").open(newline="") as f:
        old = {(d["level"],int(d["first"])):d for d in csv.DictReader(f)
               if d["method"]=="adaptive" and d["phase"]=="active"}
    nets = r.load()
    rows = []
    for level in r.j.LEVELS:
        for record in observe(r.SEEDS,level,nets[0]):
            ref = old[level,record["step"]]
            require(record["targets"]==int(ref["targets"]) and
                    record["reached"]==int(ref["reached"]) and
                    abs(record["mean_lag"]-float(ref["mean_lag"]))<1e-10,"R replay")
            rows.append(record)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    write(historical(),p.parse_args().out)
    print("PASS: binary cuts, independent reconstruction and all 30 R intervals")
