"""EXP-015N: peer evidence controls both permission and recovery speed."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015m as prev
from exp015m import lab, k, j, i, np, require, T

ARCH = j.ROOT / "results/exp015n"
SEEDS = list(range(151000,151160))
CASES = k.CASES + [("mixed", level) for level in j.LEVELS]
METHODS = ("memory","A2","B4","C8","pulse4","gate2","gate4","gate8","auto")
PAIRS = [("auto",b) for b in METHODS[:-1]]
FIELDS = prev.FIELDS


def draw(seeds, mode, level):
    if mode != "mixed":
        x, mask, y, events, worse = k.draw(seeds,mode,level)
        return x,mask,y,events,worse,lab.improved(seeds,mode,events,worse)
    # Use the same labels, masks and noise innovations as J, with new swap sizes.
    x, mask, y, events = j.draw(seeds,"random",level)
    low, high = j.LEVELS[level]
    full = np.stack([j.schedule(s,"random")[1] for s in seeds],axis=1)
    z = (x-y)/np.where(full,high,low)
    state = np.broadcast_to(np.arange(8)%2 == 1, mask.shape).copy()
    for col, seed in enumerate(seeds):
        rng = np.random.default_rng([seed,83])
        times = np.flatnonzero(events[:,col])
        sizes = np.concatenate([rng.permutation([1,2,4]) for _ in range((len(times)+2)//3)])
        for t, count in zip(times,sizes):
            prior = state[t-1,col]
            swap = np.r_[rng.choice(np.flatnonzero(prior), count, replace=False),
                         rng.choice(np.flatnonzero(~prior), count, replace=False)]
            state[t:,col,swap] ^= True
    better, worse = np.zeros_like(mask), np.zeros_like(mask)
    better[1:] = state[:-1] & ~state[1:]
    worse[1:] = ~state[:-1] & state[1:]
    require(np.array_equal(worse.any(2),events) and (state.sum(2)==4).all(),"mixed timing")
    require(np.array_equal(better.sum(2),worse.sum(2)), "mixed size")
    return y+z*np.where(state,high,low),mask,y,events,worse,better


class PeerClock:
    def __init__(self,n,detector):
        self.control = i.Membrane(n,detector)
        self.windows = prev.Windows(n)
        self.history = np.zeros((n,8),int)
        self.was_reliable = np.zeros((n,8),bool)
        self.timer = np.zeros((4,n,8),int)

    def select(self, confirmation):
        # A channel may corroborate its neighbours but cannot unlock itself.
        self.history = np.where(confirmation,10,np.maximum(0,self.history-1))
        peers = self.history>0
        count = peers.sum(1,keepdims=True)-peers
        return np.select([count>=3,count==2,count==1],[2,4,8],default=0)

    def update(self, residual, mask):
        c = self.control
        prev_vote = c.previous
        reliable = c.slow <= .65
        denom = np.maximum(mask.sum(1),1)
        sign = np.abs((np.sign(residual)*mask).sum(1))/denom
        size = (np.abs(residual)*mask/np.sqrt(c.slow+.1)).sum(1)/denom
        veto = (sign>=.75) & (size>=2)
        old, fire = c.update(residual,mask)
        selected = self.select(prev_vote & c.previous & self.was_reliable)
        self.was_reliable = reliable
        # M's fixed-window tests are read before any cooldown. Timers below
        # are independent, including when a peer signal arrives mid-window.
        win = self.windows
        active,start,widths = win.update(residual,mask,veto)
        slot = win.t-1
        passed = []
        for width, minimum in ((2,2),(4,3),(8,6)):
            recent = (slot-np.arange(width))%32
            past = (slot-width-np.arange(24))%32
            nr = win.seen[recent].sum(0)
            no = win.seen[past].sum(0)
            passed.append((nr>=minimum)&(no>=16)&(win.err[past].sum(0)>=1.5*no)
                          &(win.err[recent].sum(0)<=.20*nr))
        eligible = mask & ~veto[:,None] & (residual**2<=.64)
        candidate = np.select([selected==w for w in (2,4,8)],passed,default=False)
        launch = np.stack([*passed,candidate]) & eligible & (selected>0) & (self.timer==0)
        self.timer[launch] = 18
        fast = (self.timer>14) & eligible
        np.maximum(self.timer-1,0,out=self.timer)
        chosen = np.stack([np.full_like(selected,w) for w in (2,4,8)]+[selected])
        sources = np.where(launch,chosen,0)
        zero = np.zeros_like(mask)
        return (np.stack([zero,*active[:3],old[2,:,None]&mask,*fast]),
                np.stack([zero,*start[:3],fire[:,None]&mask,*launch]),
                np.stack([zero,*widths[:3],zero,*sources]))


def simulate(seeds,mode,level,nets):
    n = len(seeds)
    x,mask,labels,events,worse,better = draw(seeds,mode,level)
    clock = PeerClock(n,nets[0])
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
        updates[t], started[t], widths = clock.update(residual,m)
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
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats


def self_test(nets):
    for mode in ("partial","random","block","split","stable","drift"):
        seeds = [411,412]
        ref = prev.simulate(seeds,mode,"original",nets)
        out = simulate(seeds,mode,"original",nets)
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[:5],expected[[0,1,2,3,6]],rtol=0,atol=1e-10),"M scores")
        require(np.array_equal(out[2][:,:5],ref[2][:,[0,1,2,3,6]]),"M activity")
    gate = PeerClock(4,nets[0])
    votes = np.arange(8)[None,:]<np.arange(4)[:,None]
    for t in range(11):
        width = gate.select(votes if not t else np.zeros_like(votes))
        expected = [0,8,4,2] if t<10 else [0]*4
        require(width[:,-1].tolist()==expected,"width selection or expiry")
        require(width[:,0].tolist()==[0]+expected[:3],"self vote")
    data = draw([411,412],"mixed","original")
    require(set(data[4].sum(2).ravel())=={0,1,2,4},"mix")
    clock = PeerClock(1,nets[0])
    mask = np.ones((1,8),bool)
    for t in range(40):
        _,_,source = clock.update(np.full((1,8),2. if t<24 else .01),mask)
        require(not source[5:].any(),"unconfirmed starts")
    print("PASS: M parity, self exclusion, persistence, mixed sizes and quiet clock")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(997).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"summary.csv").open("w",newline="") as f, \
         (folder/"activity.csv").open("w",newline="") as g, \
         (folder/"trajectory.csv").open("w",newline="") as h:
        out,act,raw = [csv.writer(handle,lineterminator="\n") for handle in (f,g,h)]
        out.writerow(["mode","level","metric","method","control","steps","mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        act.writerow(["mode","level","method",*FIELDS])
        raw.writerow(["mode","level","method","seed","total","early",*FIELDS])
        for mode,level in CASES:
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
    return prev.load()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("exp015n-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
