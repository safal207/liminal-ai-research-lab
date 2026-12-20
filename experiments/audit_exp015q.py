"""Descriptive breakdown of the original mixed scenario by switch size."""
import csv
import sys
import exp015q as q
from exp015q import np, require


def replay():
    seeds = q.SEEDS
    n = len(seeds)
    detector,reader = q.load()
    x,mask,y,events,worse,better = q.base.base.draw(seeds,"mixed","original")
    clock = q.PeerClock(seeds,detector,"mixed")
    subset = [q.METHODS.index(m) for m in ("global","local","hybrid")]
    memory = np.ones((3,n,8))
    loss = np.zeros((q.T,3,n))
    fast = np.zeros((q.T,3,n,8),bool)
    for t in range(q.T):
        pred = q.i.forecast(x[t],mask[t],memory,reader)
        loss[t] = (pred-y[t].T)**2
        residual = x[t]-y[t]
        fast[t] = clock.update(residual,mask[t])[0][subset]
        rate = np.where(fast[t],.50,.15)
        memory = np.where(mask[t],memory+rate*(residual**2-memory),memory)
    # The assessor reads switch sizes only after the replay.
    totals = np.zeros((3,3))
    delays = np.zeros_like(totals)
    misses = np.zeros_like(totals)
    count = np.zeros(3,int)
    targets = np.zeros(3,int)
    for t,col in zip(*np.where(events)):
        improved = better[t,col]
        k = [1,2,4].index(int(improved.sum()))
        count[k] += 1
        targets[k] += improved.sum()
        totals[k] += loss[t:t+16,:,col].sum(0)
        seen = fast[t:t+16,:,col][:,:,improved]
        delays[k] += np.where(seen.any(0),seen.argmax(0),16).sum(1)
        misses[k] += (~seen.any(0)).sum(1)
    with (q.ARCH/"summary.csv").open(newline="") as f:
        rows = {r["method"]:r for r in csv.DictReader(f) if r["mode"]=="mixed"
                and r["level"]=="original" and r["control"]=="global" and r["metric"]=="early"}
    with (q.ARCH/"activity.csv").open(newline="") as f:
        stats = {r["method"]:r for r in csv.DictReader(f) if r["mode"]=="mixed"
                 and r["level"]=="original"}
    for index,name in enumerate(("global","local","hybrid")):
        row = rows["local"] if index==0 else rows[name]
        mse = float(row["control_mse" if index==0 else "mse"])
        require(abs(totals[:,index].sum()/(16*count.sum())-mse)<1e-10,"MSE discrepancy")
        r = stats[name]
        lag = sum(t*int(r["lag"+str(t)]) for t in range(16))+16*int(r["miss"])
        require(int(r["targets"])==targets.sum() and delays[:,index].sum()==lag,"latency")
        require(int(r["miss"])==misses[:,index].sum(),"misses")
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["switched","events","improvements","method","early_mse",
                     "gain_vs_global_pct","mean_lag","misses"])
    for k,size in enumerate((2,4,8)):
        for idx,name in enumerate(("global","local","hybrid")):
            writer.writerow([size,count[k],targets[k],name,totals[k,idx]/(16*count[k]),
                             100*(1-totals[k,idx]/totals[k,0]),delays[k,idx]/targets[k],
                             int(misses[k,idx])])


if __name__=="__main__":
    replay()
