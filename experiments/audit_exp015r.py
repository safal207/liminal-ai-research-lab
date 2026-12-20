"""Post-protocol timing check. Group the cycle by 40-step intervals."""
import csv
import sys
import exp015r as lab
from exp015r import np, require, T

FOCUS = ("gate2","global","protected2","adaptive")


def inspect(level,nets,writer,reference,counts):
    n = len(lab.SEEDS)
    x,mask,y,events,worse,better = lab.draw(lab.SEEDS,"cycle",level)
    clock = lab.PeerClock(lab.SEEDS,nets[0],"cycle")
    keep = [lab.METHODS.index(m) for m in FOCUS]
    memory = np.ones((len(keep),n,8))
    loss = np.zeros((T,len(keep),n))
    starts = np.zeros_like(loss,bool)
    fast = np.zeros((*loss.shape,8),bool)
    high = np.zeros((T,n),bool)
    for t in range(T):
        pred = lab.i.forecast(x[t],mask[t],memory,nets[1])
        loss[t] = (pred-y[t].T)**2
        residual = x[t]-y[t]
        active,launched,_ = clock.update(residual,mask[t])
        fast[t] = active[keep]
        starts[t] = launched[keep].any(2)
        high[t] = clock.pool>=lab.THRESHOLD
        rate = np.where(fast[t],.50,.15)
        memory = np.where(mask[t],memory+rate*(residual**2-memory),memory)

    # Read event labels only for the retrospective scoring below.
    for u,name in enumerate(FOCUS):
        missed = 0
        for phase,begin,end in lab.PHASES:
            ref = reference[level,phase,name]
            require(abs(loss[begin:end,u].mean()-float(ref["mse"]))<1e-10,"MSE")
            require(starts[begin:end,u].sum()==int(ref["starts"]),"starts")
            require(fast[begin:end,u].sum()==int(ref["fast"]),"updates")
            require(high[begin:end].sum()==int(ref["confident"]),"trust")
            width = 300 if phase=="before" else 40
            for a in range(begin,end,width):
                b = a+width
                total = width*n
                launched = starts[a:b,u].sum()
                row = [level,phase,name,a,b-1,total,loss[a:b,u].mean(),
                       launched,1000*launched/total,100*high[a:b].mean()]
                if phase=="active":
                    require(events[a].all() and not events[a+1:b].any(),"cycle timing")
                    target = fast[a:a+16,u][:,better[a]]
                    reached = target.any(0)
                    missed += (~reached).sum()
                    lag = np.where(reached,target.argmax(0),16)
                    row.extend([reached.size,reached.sum(),lag.mean()])
                else:
                    row.extend(["","",""])
                writer.writerow(row)
        require(missed==int(counts[level,name]["miss"]),"missed targets")


if __name__=="__main__":
    nets = lab.load()
    with (lab.ARCH/"phases.csv").open(newline="") as f:
        reference = {(x["level"],x["phase"],x["method"]):x for x in csv.DictReader(f)}
    with (lab.ARCH/"activity.csv").open(newline="") as f:
        counts = {(x["level"],x["method"]):x for x in csv.DictReader(f) if x["mode"]=="cycle"}
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["level","phase","method","first","last","steps","mse","starts",
                     "starts_per_1000","confident_pct","targets","reached","mean_lag"])
    for level in lab.j.LEVELS:
        inspect(level,nets,writer,reference,counts)
