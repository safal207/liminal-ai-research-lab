"""Descriptive audit after EXP-015P. No changes to the protocol decision."""
import csv
import sys
import exp015p as p
from exp015p import np, require


def audit(mode,nets):
    level = "original"
    seeds = p.SEEDS
    x,m,y,*_ = p.base.draw(seeds,"mixed",level)
    c = p.PeerClock(seeds,nets[0],mode)
    a,b = map(p.METHODS.index,("pooled","personal"))
    steps = changed = channels = windows = launches = fast = 0
    bins = np.zeros((2,len(seeds)),int)
    for t in range(p.T):
        updates,starts,_ = c.update(x[t]-y[t],m[t])
        peers = c.ttl[:2]>0
        diff = peers[0]!=peers[1]
        width = p.width(peers)
        changed_width = width[0]!=width[1]
        require((peers.sum(2)[0]==peers.sum(2)[1]).all(),"active count")
        require(not (changed_width & ~diff).any(),"unexpected recipient")
        if t>=100:
            steps += len(seeds)
            changed += diff.any(1).sum()
            channels += diff.sum()
            windows += changed_width.sum()
            launches += (starts[a]!=starts[b]).sum()
            fast += (updates[a]!=updates[b]).sum()
            bins += starts[[a,b]].any(2)
    with (p.ARCH/"activity.csv").open(newline="") as f:
        rows = {r["method"]:r for r in csv.DictReader(f)
                if r["mode"]==mode and r["level"]==level}
    for model,n in zip(("pooled","personal"),bins.sum(1)):
        require(n==int(rows[model]["starts"]),"replay")
    return [mode,level,steps,changed,channels,windows,launches,fast]


if __name__=="__main__":
    nets = p.load()
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(["mode","level","steps","different_sets","different_memberships",
                     "different_widths","different_starts","different_updates"])
    for mode in ("mixed","fixed","moving"):
        writer.writerow(audit(mode,nets))
