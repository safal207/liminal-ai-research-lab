"""EXP-015R: sensitivity under shared protective admission, with quiet return."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015q as base
from exp015q import j, i, np, require, T, FIELDS, STRESS
from exp015p import PeerClock as AdmissionClock
from exp015o import draw as draw_original

ARCH = j.ROOT / "results/exp015r"
SEEDS = list(range(199000,199160))
CASES = base.CASES + [("cycle",level) for level in j.LEVELS]
METHODS = ("memory","pulse4","gate2","auto","repAuto","global",
           "protected2","protected8","adaptive")
PAIRS = [("adaptive",b) for b in ("global","gate2","protected2","protected8","memory")]
PAIRS += [("protected2",b) for b in ("global","gate2","memory")]
PHASES = (("before",100,400),("active",400,800),("after",800,1200))
THRESHOLD = .60


def draw(seeds,mode,level):
    if mode!="cycle":
        return draw_original(seeds,"mixed" if mode in STRESS else mode,level)
    # Use the same innovations as the static scenario. No change in contrast.
    x,mask,y,events = j.draw(seeds,"stable",level)
    low,high = j.LEVELS[level]
    initial = np.arange(8)%2==1
    z = (x-y)/np.where(initial,high,low)
    events[400:800:40] = True
    swapped = (events.cumsum(0)%2==1)[...,None]
    state = swapped ^ initial
    worse = events[...,None] & state
    better = events[...,None] & ~state
    return y+z*np.where(state,high,low),mask,y,events,worse,better


def sensitivity(granted,pool):
    short = 2*granted
    long = 8*granted
    adaptive = np.where(pool[:,None]>=THRESHOLD,short,long)
    return short,long,adaptive


class PeerClock(AdmissionClock):
    """Reuse P's common trust, quota, accepted senders and expiry without refitting."""
    def __init__(self,seeds,detector,mode):
        super().__init__(seeds,detector,mode)
        self.timer = np.zeros((len(METHODS)-2,len(seeds),8),int)

    def decide(self,confirmation,residual,mask):
        g2,auto,rep,glob,_,_ = super().decide(confirmation,residual,mask)
        # glob>0 already excludes self. Trust is available after this prediction.
        short,long,adaptive = sensitivity(glob>0,self.pool)
        return np.stack([g2,auto,rep,glob,short,long,adaptive])


def simulate(seeds,mode,level,nets):
    n = len(seeds)
    x,mask,labels,events,worse,better = draw(seeds,mode,level)
    clock = PeerClock(seeds,nets[0],mode)
    shape = (T,len(METHODS),n)
    updates = np.zeros((*shape,8),bool)
    started = np.zeros_like(updates)
    sources = np.zeros((3,len(METHODS),n),int)
    loss = np.zeros(shape)
    memory = np.ones((*shape[1:],8))
    confident = np.zeros((T,n),bool)
    for t in range(T):
        m = mask[t]
        pred = i.forecast(x[t],m,memory,nets[1])
        loss[t] = (pred-labels[t].T)**2
        residual = x[t]-labels[t]
        updates[t], started[t], widths = clock.update(residual,m)
        confident[t] = clock.pool>=THRESHOLD
        if t>=100:
            for a,w in enumerate((2,4,8)):
                sources[a] += (widths==w).sum(2)
        rate = np.where(updates[t],.50,.15)
        memory = np.where(m,memory+rate*(residual**2-memory),memory)

    require(np.isfinite(loss).all(),"finite")
    require(not (updates & ~mask[:,None]).any(),"mask")
    require(not (started & ~updates).any(),"invalid starts")
    windows = np.zeros_like(events)
    new_hits = np.zeros((len(METHODS),n),int)
    bad_hits = np.zeros_like(new_hits)
    hist = np.zeros((17,*new_hits.shape),int)
    for t,col in zip(*np.where(events)):
        windows[t:t+16,col] = True
        fast = updates[t:t+16,:,col]
        bad_hits[:,col] += (fast.any(0) & worse[t,col]).sum(1)
        new_hits[:,col] += (started[t:t+16,:,col].any(0) & better[t,col]).sum(1)
        selected = fast[:,:,better[t,col]]
        lag = np.where(selected.any(0),selected.argmax(0),16)
        np.add.at(hist[:,:,col],(lag,np.arange(len(METHODS))[:,None]),1)
    require(np.array_equal(windows.sum(0),16*events.sum(0)),"disjoint windows")
    targets = better.sum((0,2))
    require((hist.sum(0)==targets).all(),"latency")
    outside = ~windows & (np.arange(T)[:,None]>=100)
    launches = started.any(3)
    stats = np.stack(np.broadcast_arrays(
        events.sum(0),targets,launches[100:].sum(0),(launches*outside[:,None,:]).sum(0),
        outside.sum(0),updates[100:].sum((0,3)),mask[100:].sum((0,2)),
        new_hits,bad_hits,*sources,*hist))
    phases = {}
    if mode=="cycle":
        for name,a,b in PHASES:
            phases[name] = (loss[a:b].sum(0),launches[a:b].sum(0),
                            updates[a:b].sum((0,3)),confident[a:b].sum(0))
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats,phases


def self_test(nets):
    seeds = [811,812]
    for mode,level in (("mixed","original"),("stable","weak"),("moving","original")):
        ref = base.simulate(seeds,mode,level,nets)
        out = simulate(seeds,mode,level,nets)
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[:6],expected[:6],rtol=0,atol=1e-10),"Q scores")
        require(np.array_equal(out[2][:,:6],ref[2][:,:6]),"Q activity")
    for level in j.LEVELS:
        x,mask,y,ev,w,b = draw(seeds,"cycle",level)
        sx,sm,sy,_ = j.draw(seeds,"stable",level)
        require(np.array_equal(y,sy) and np.array_equal(mask,sm),"innovations")
        require(np.allclose(x[~(ev.cumsum(0)%2==1)],sx[~(ev.cumsum(0)%2==1)]),"quiet return")
        require(np.array_equal(np.flatnonzero(ev[:,0]),np.arange(400,800,40)),"times")
        require((w.sum(2)==4*ev).all() and (b.sum(2)==4*ev).all() and not (b&w).any(),"flips")
    grants = np.array([[True,False],[True,False]])
    short,long,adaptive = sensitivity(grants,np.array([.59999,.60]))
    require(adaptive.tolist()==[[8,0],[2,0]],"threshold")
    require(np.array_equal(short>0,long>0) and np.array_equal(adaptive>0,grants),"permission")
    c = PeerClock(seeds,nets[0],"cycle")
    vote = np.zeros((2,8),bool)
    vote[:,0] = True
    for t in range(9):
        signal = c.decide(vote if t==0 else np.zeros_like(vote),np.zeros((2,8)),np.ones_like(vote))
        require(not signal[3:,:,0].any(),"self vote")
        require((signal[6,:,1]==(0 if t<3 else 2 if t<8 else 8)).all(),"causal trust")
    out = simulate(seeds,"cycle","weak",nets)
    one = simulate(seeds[:1],"cycle","weak",nets)
    for a,b in zip(out[:3],one[:3]):
        require(np.allclose(a[...,0],b[...,0],rtol=0,atol=1e-10),"seed isolation")
    print("PASS: Q parity, cycle, common admission, threshold, self exclusion, timing and isolation")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(1001).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"phases.csv").open("w",newline="") as d, \
         (folder/"summary.csv").open("w",newline="") as f, \
         (folder/"activity.csv").open("w",newline="") as g, \
         (folder/"trajectory.csv").open("w",newline="") as h:
        out,act,raw = [csv.writer(handle,lineterminator="\n") for handle in (f,g,h)]
        out.writerow(["mode","level","metric","method","control","steps","mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        act.writerow(["mode","level","method",*FIELDS])
        raw.writerow(["mode","level","method","seed","total","early",*FIELDS])
        audit = csv.writer(d,lineterminator="\n")
        audit.writerow(["level","phase","method","seed","steps","loss","starts","fast","confident"])
        for mode,level in CASES:
            total,early,stats,phases = simulate(SEEDS,mode,level,nets)
            if mode=="cycle":
                for name,a,b in PHASES:
                    losses,starts,fast,confident = phases[name]
                    for u,method in enumerate(METHODS):
                        for z,seed in enumerate(SEEDS):
                            audit.writerow([level,name,method,seed,b-a,losses[u,z],starts[u,z],
                                            fast[u,z],confident[z]])
            for u,method in enumerate(METHODS):
                act.writerow([mode,level,method,*stats[:,u].sum(1)])
                for z,seed in enumerate(SEEDS):
                    raw.writerow([mode,level,method,seed,total[u,z],early[u,z],*stats[:,u,z]])
            count = stats[0,0].sum()*16
            steps = (T-100)*len(SEEDS)
            subsets = [("all",total,steps)]
            if count:
                subsets += [("early",early,count),("outside",total-early,steps-count)]
            for metric,sums,size in subsets:
                agg = sums.sum(1)
                boot = np.stack([r[draws].sum(1) for r in sums])
                for a,b in PAIRS:
                    u,v = METHODS.index(a),METHODS.index(b)
                    ci = np.quantile(100*(1-boot[u]/boot[v]),[.025,.975])
                    out.writerow([mode,level,metric,a,b,size,agg[u]/size,agg[v]/size,
                                  100*(1-agg[u]/agg[v]),*ci])
            print(mode,level,flush=True)


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest,path = line.split()
        raw = (j.ROOT/path).read_bytes().replace(b"\r\n",b"\n")
        require(hashlib.sha256(raw).hexdigest()==digest,path)
    return base.load()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("exp015r-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
