"""Post-hoc timing audit of C vs A on original partial swaps. No fitting."""
import csv
from pathlib import Path
import sys
import exp015l as lab
from exp015l import np, require, i, k, T


def audit(replay, output):
    nets = lab.load()
    seeds = lab.SEEDS
    x,m,y,events,worse = k.draw(seeds, "partial", "original")
    better = lab.improved(seeds, "partial", events, worse)
    n = len(seeds)
    recovery = lab.Recovery(n)
    memory = np.ones((2,n,8))
    slow = memory[0].copy()
    loss = np.zeros((T,2,n))
    active = np.zeros_like(m)
    for t in range(T):
        pred = i.forecast(x[t],m[t],memory,nets[1])
        loss[t] = (pred-y[t].T)**2
        residual = x[t]-y[t]
        count = np.maximum(m[t].sum(1),1)
        sign = np.abs((np.sign(residual)*m[t]).sum(1))/count
        size = (np.abs(residual)*m[t]/np.sqrt(slow+.1)).sum(1)/count
        active[t],_ = recovery.update(residual,m[t],(sign>=.75) & (size>=2))
        slow = np.where(m[t],.97*slow+.03*residual**2,slow)
        rate = np.where(np.stack([np.zeros_like(m[t]),active[t]]),.5,.15)
        memory = np.where(m[t],memory+rate*(residual**2-memory),memory)

    with (replay/"trajectory.csv").open() as f:
        ref = {(r["method"], int(r["seed"])):r for r in csv.DictReader(f)
               if r["mode"] == "partial" and r["level"] == "original"}
    first, col, chan = np.where(better)
    offsets = np.arange(16)
    idx = first[:,None]+offsets
    reached = active[idx,col[:,None],chan[:,None]]
    delays = np.where(reached.any(1), reached.argmax(1), 16)
    counts = np.bincount(delays,minlength=17)
    require(sum(int(ref["C",s]["better_hit"]) for s in seeds) == counts[:16].sum(),"coverage")
    scores = []
    for z,method in enumerate(("A","C")):
        vals = loss[idx,z,col[:,None]]
        for metric, actual in (("total",loss[100:,z].sum(0)),
                               ("early",np.bincount(col,weights=vals.sum(1),minlength=n))):
            require(np.allclose(actual,[float(ref[method,s][metric]) for s in seeds],
                                rtol=0,atol=1e-10), "replay")
        scores.append(vals)
    with output.open("w",newline="") as f:
        wr = csv.writer(f,lineterminator="\n")
        wr.writerow(["first_offset","last_offset","first_accelerations","mse_A","mse_C","gain_pct"])
        for a,b in [(0,3),(4,7),(8,11),(12,15)]:
            p,q = (v[:,a:b+1].mean() for v in scores)
            wr.writerow([a,b,counts[a:b+1].sum(),p,q,100*(1-q/p)])
        wr.writerow(["missed","","%d" % counts[16],"","",""])
    print("first update counts from offset 0 to 15 and misses:",counts)
    print("median offset among hits:",np.median(delays[delays<16]))


if __name__ == "__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
