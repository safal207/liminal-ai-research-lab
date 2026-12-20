"""Descriptive audit. Replay mixed trajectories and stratify after prediction."""
import csv
from pathlib import Path
import sys
import exp015n as n
from exp015n import np, require


def audit(replay, output):
    nets = n.load()
    with (replay/"trajectory.csv").open() as f:
        ref = {(r["level"],r["method"],int(r["seed"])):r
               for r in csv.DictReader(f) if r["mode"]=="mixed"}
    with output.open("w",newline="") as f:
        wr = csv.writer(f,lineterminator="\n")
        wr.writerow(["level","changed_channels","events","improvements","new2","new4","new8",
                     "no_new_start","median_offset",*n.METHODS])
        for level in n.j.LEVELS:
            x,mask,labels,events,worse,better = n.draw(n.SEEDS,"mixed",level)
            clock = n.PeerClock(len(n.SEEDS),nets[0])
            dim = (len(n.METHODS),len(n.SEEDS))
            errors = np.empty((n.T,*dim))
            chosen = np.zeros_like(mask,dtype=np.int8)
            memory = np.ones((*dim,8))
            for t in range(n.T):
                pred = n.i.forecast(x[t],mask[t],memory,nets[1])
                errors[t] = (pred-labels[t].T)**2
                residual = x[t]-labels[t]
                active,_,widths = clock.update(residual,mask[t])
                chosen[t] = widths[-1]
                rate = np.where(active,.50,.15)
                memory = np.where(mask[t],memory+rate*(residual**2-memory),memory)
            # All true change flags are withheld from the clock.
            early = np.zeros_like(events)
            for t,col in zip(*np.where(events)):
                early[t:t+16,col] = True
            for metric,vals in [("total",errors[100:].sum(0)),
                                ("early",(errors*early[:,None,:]).sum(0))]:
                for z,method in enumerate(n.METHODS):
                    expected = [float(ref[level,method,s][metric]) for s in n.SEEDS]
                    require(np.allclose(vals[z],expected,atol=1e-10,rtol=0),"replay")
            starts = 0
            for size in (1,2,4):
                selection = better.sum(2)==size
                t,col = np.where(selection)
                window = t[:,None]+np.arange(16)
                mse = errors[window,:,col[:,None]].mean(axis=(0,1))
                u,b,c = np.where(better & selection[:,:,None])
                vals = chosen[u[:,None]+np.arange(16),b[:,None],c[:,None]]
                require(((vals>0).sum(1)<=1).all(),"repeated launch")
                hist = [int((vals==w).sum()) for w in (2,4,8)]
                count = sum(hist)
                starts += count
                lag = np.where(vals>0)[1]
                wr.writerow([level,2*size,len(t),len(u),*hist,len(u)-count,
                             np.median(lag) if count else "",*mse])
            require(starts==sum(int(ref[level,"auto",s]["new_hits"]) for s in n.SEEDS),"new hits")
            print("PASS:",level)


if __name__ == "__main__":
    audit(Path(sys.argv[1]),Path(sys.argv[2]))
