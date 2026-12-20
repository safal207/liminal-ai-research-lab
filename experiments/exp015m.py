"""EXP-015M: recovery timing with frozen networks and paired trajectories."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015l as lab
from exp015l import k, j, i, np, require, T

ARCH = j.ROOT / "results/exp015m"
SEEDS = list(range(139000,139160))
METHODS = ("memory","A2","B4","C8","Dauto","strict8","pulse4")
PAIRS = ([(a,"memory") for a in METHODS[1:]]
         + [(a,"C8") for a in ("A2","B4","Dauto","strict8")]
         + [("Dauto",a) for a in ("A2","B4","strict8","pulse4")])
FIELDS = ("events","targets","starts","outside_starts","outside_steps","fast","seen",
          "new_hits","worse_hits","from2","from4","from8",
          *[f"lag{d}" for d in range(16)],"miss")


class Windows:
    """Compare recent observed errors with the 24 preceding steps per channel."""
    def __init__(self,n):
        self.err = np.zeros((32,n,8))
        self.seen = np.zeros_like(self.err,dtype=int)
        self.t = 0
        self.timer = np.zeros((5,n,8),int)

    def update(self,residual,mask,veto):
        slot = self.t % 32
        self.t += 1
        e = residual**2
        self.err[slot] = e*mask
        self.seen[slot] = mask
        eligible = mask & ~veto[:,None] & (e <= .64)
        fixed, strict = [], []
        for width, minimum, high, low in [(2,2,3.,.001),(4,3,2.5,.04),(8,6,2.25,.18)]:
            recent = (slot-np.arange(width)) % 32
            past = (slot-width-np.arange(24)) % 32
            er = self.err[recent].sum(0)
            eo = self.err[past].sum(0)
            nr = self.seen[recent].sum(0)
            no = self.seen[past].sum(0)
            valid = (nr>=minimum) & (no>=16)
            fixed.append(valid & (eo>=1.5*no) & (er<=.20*nr))
            strict.append((nr>= (width if width<8 else minimum)) & valid &
                          (eo>=high*no) & (er<=low*nr))
        choice = np.select(strict,[2,4,8],default=0)
        triggers = np.stack([*fixed,choice>0,strict[2]])
        started = triggers & eligible & (self.timer==0)
        self.timer[started] = 18
        active = (self.timer>14) & eligible
        np.maximum(self.timer-1,0,out=self.timer)
        widths = np.where(started, np.stack([np.full_like(choice,w) for w in (2,4,8)]
                          + [choice,np.full_like(choice,8)]), 0)
        return active,started,widths


def simulate(seeds,mode,level,nets):
    n = len(seeds)
    x,mask,labels,events,worse = k.draw(seeds,mode,level)
    control = i.Membrane(n,nets[0])
    clock = Windows(n)
    shape = (T,len(METHODS),n)
    updates = np.zeros((*shape,8),bool)
    started = np.zeros_like(updates)
    sources = np.zeros((3,len(METHODS),n),int)
    loss = np.zeros(shape)
    memory = np.ones((*shape[1:],8))
    for t in range(T):
        m = mask[t]
        pred = i.forecast(x[t],m,memory,nets[1])
        loss[t] = (pred-labels[t].T)**2
        residual = x[t]-labels[t]
        count = np.maximum(m.sum(1),1)
        sign = np.abs((np.sign(residual)*m).sum(1))/count
        size = (np.abs(residual)*m/np.sqrt(control.slow+.1)).sum(1)/count
        active,start,widths = clock.update(residual,m,(sign>=.75)&(size>=2))
        old,fire = control.update(residual,m)
        updates[t,1:6], started[t,1:6] = active,start
        updates[t,6] = old[2,:,None] & m
        started[t,6] = fire[:,None] & m
        if t>=100:
            for a,w in enumerate((2,4,8)):
                sources[a,1:6] += (widths==w).sum(2)
        rate = np.where(updates[t],.50,.15)
        memory = np.where(m,memory+rate*(residual**2-memory),memory)

    require(np.isfinite(loss).all(),"finite")
    require(not (updates & ~mask[:,None]).any(),"mask")
    require(not (started & ~updates).any(),"invalid starts")
    better = lab.improved(seeds,mode,events,worse)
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
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats


def self_test(nets):
    for mode in ("partial","random","block","split","stable","drift"):
        seeds = [301,302]
        ref = lab.simulate(seeds,mode,"original",nets)
        out = simulate(seeds,mode,"original",nets)
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[[0,3,6]],expected[[0,2,4]],rtol=0,atol=1e-10),"L parity")
        stats = out[2][:,3]
        require(np.array_equal(stats[[0,1,8,2,3,4,5,6]],ref[2][[0,1,2,4,5,6,7,8],2]),"C8 counts")
        require(np.array_equal(stats[12:28].sum(0),ref[2][3,2]),"C8 hits")
    g = Windows(1)
    traces = [[] for _ in range(5)]
    for t in range(40):
        v = np.full((1,8),2. if t<24 else .01)
        mask = np.ones_like(v,bool)
        mask[:,1] = False
        active,start,widths = g.update(v,mask,np.array([False]))
        require(not active[:,:,1].any(),"missing")
        for a in range(5):
            if start[a,0,0]:
                traces[a].append((t,widths[a,0,0]))
    require(traces == [[(25,2)],[(27,4)],[(31,8)],[(25,2)],[(31,8)]],"timing")
    print("PASS: L parity, causal windows, latency, masks and adaptive choice")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(996).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"summary.csv").open("w",newline="") as f, \
         (folder/"activity.csv").open("w",newline="") as g, \
         (folder/"trajectory.csv").open("w",newline="") as h:
        out,act,raw = [csv.writer(handle,lineterminator="\n") for handle in (f,g,h)]
        out.writerow(["mode","level","metric","method","control","steps","mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        act.writerow(["mode","level","method",*FIELDS])
        raw.writerow(["mode","level","method","seed","total","early",*FIELDS])
        for mode,level in k.CASES:
            total,early,stats = simulate(SEEDS,mode,level,nets)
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
    return lab.load()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("exp015l-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
