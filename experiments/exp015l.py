"""EXP-015L: 2x2 directional acceleration test with frozen K inputs."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015k as k
from exp015k import j, i, np, require, T

ARCH = j.ROOT / "results/exp015l"
SEEDS = list(range(127000, 127160))
METHODS = ("A", "B", "C", "D", "pulse4")
PAIRS = (("D","B"), ("C","A"), ("D","A"), ("D","C"), ("B","A"),
         ("D","pulse4"), ("C","pulse4"))
FIELDS = ("events", "targets_each_way", "worse_hit", "better_hit", "starts",
          "outside_starts", "outside_steps", "fast_updates", "observations")


class Recovery:
    """Compare two adjacent causal windows of observed squared residuals."""
    def __init__(self, n):
        self.err = np.zeros((32,n,8))
        self.seen = np.zeros((32,n,8), int)
        self.recent = np.zeros((n,8))
        self.old = np.zeros((n,8))
        self.nr = np.zeros((n,8), int)
        self.no = np.zeros((n,8), int)
        self.timer = np.zeros((n,8), int)
        self.t = 0

    def update(self, residual, mask, veto):
        tail, mid = self.t % 32, (self.t-8) % 32
        self.t += 1
        e = residual**2
        value = np.where(mask, e, 0.)
        self.old += self.err[mid]-self.err[tail]
        self.no += self.seen[mid]-self.seen[tail]
        self.recent += value-self.err[mid]
        self.nr += mask-self.seen[mid]
        self.err[tail], self.seen[tail] = value, mask
        eligible = mask & ~veto[:,None] & (e <= .64)
        candidate = ((self.nr >= 6) & (self.no >= 16) &
                     (self.old >= 1.5*self.no) & (self.recent <= .20*self.nr))
        start = candidate & eligible & (self.timer == 0)
        self.timer[start] = 18
        active = (self.timer > 14) & eligible
        np.maximum(0, self.timer-1, out=self.timer)
        return active, start.any(1)


def improved(seeds, mode, events, worse):
    # Reconstruct the simulator's opposite swaps for scoring only.
    better = np.zeros_like(worse)
    for col, seed in enumerate(seeds):
        if mode not in ("block", "split"):
            high = j.schedule(seed, mode)[1]
            better[1:,col] = high[:-1] & ~high[1:]
        else:
            rng = np.random.default_rng([seed,82])
            flags = np.arange(8) % 2 == 1
            for t in np.flatnonzero(events[:,col]):
                before = flags.copy()
                if mode == "block":
                    lo = 4*rng.integers(2)
                    flags[lo:lo+4] ^= True
                else:
                    for lo in (0,4):
                        group = flags[lo:lo+4]
                        group[[rng.choice(np.flatnonzero(group)),
                               rng.choice(np.flatnonzero(~group))]] ^= True
                require(np.array_equal(flags & ~before, worse[t,col]), "direction mismatch")
                better[t,col] = before & ~flags
    require(not (better & worse).any(), "overlap")
    require(np.array_equal(better.sum(2), worse.sum(2)), "asymmetric event counts")
    return better


def simulate(seeds, mode, level, nets):
    n = len(seeds)
    x, mask, labels, events, worse = k.draw(seeds, mode, level)
    scope, recovery = k.Scopes(n,nets[0]), Recovery(n)
    shape = (T, len(METHODS), n)
    updates = np.zeros((*shape,8), bool)
    starts = np.zeros(shape, bool)
    loss = np.zeros(shape)
    memory = np.ones((*shape[1:],8))
    for t in range(T):
        m = mask[t]
        pred = i.forecast(x[t], m, memory, nets[1])
        loss[t] = (pred-labels[t].T)**2
        residual = x[t]-labels[t]
        scale = np.sqrt(scope.gate.slow+.1)
        count = np.maximum(m.sum(1),1)
        sign = np.abs((np.sign(residual)*m).sum(1))/count
        size = (np.abs(residual)*m/scale).sum(1)/count
        rec, launch = recovery.update(residual,m,(sign>=.75) & (size>=2))
        old, fire = scope.update(residual,m)
        updates[t] = np.stack((old[0],old[4],rec,old[4] | rec,old[1]))
        starts[t] = np.stack((fire[0],fire[4],launch,fire[4] | launch,fire[1]))
        rate = np.where(updates[t], .50, .15)
        memory = np.where(m, memory+rate*(residual**2-memory), memory)

    require(np.isfinite(loss).all(), "non-finite scores")
    require(not (updates & ~mask[:,None]).any(), "masked updates")
    require(np.array_equal(updates[:,3], updates[:,1] | updates[:,2]), "union")
    better = improved(seeds,mode,events,worse)
    windows = np.zeros_like(events)
    hits = np.zeros((2,len(METHODS),n),int)
    for t,col in zip(*np.where(events)):
        windows[t:t+16,col] = True
        reached = updates[t:t+16,:,col].any(0)
        hits[0,:,col] += (reached & worse[t,col]).sum(1)
        hits[1,:,col] += (reached & better[t,col]).sum(1)
    require(np.array_equal(windows.sum(0),16*events.sum(0)), "window overlap")
    outside = ~windows & (np.arange(T)[:,None]>=100)
    stats = np.stack(np.broadcast_arrays(
        events.sum(0), worse.sum((0,2)), hits[0], hits[1], starts[100:].sum(0),
        (starts*outside[:,None,:]).sum(0), outside.sum(0), updates[100:].sum((0,3)),
        mask[100:].sum((0,2))))
    return loss[100:].sum(0), (loss*windows[:,None,:]).sum(0), stats


def self_test(nets):
    for mode in ("partial","random","block","split","stable","drift"):
        seeds = [211,212]
        ref = k.simulate(k.draw(seeds,mode,"original"),nets)
        out = simulate(seeds,mode,"original",nets)
        for actual, expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[[0,1,4]],expected[[0,4,1]],rtol=0,atol=1e-10),"K parity")
        require(np.array_equal(out[2][[0,1,2,4,5,6,7,8],1],ref[2][[0,3,4,5,6,7,8,9],4]),
                "K activity")
    gate = Recovery(1)
    m = np.ones((1,8),bool)
    trace = []
    for t in range(40):
        v = np.full((1,8),2. if t<24 else .2)
        v[:,1] = 2.
        obs = m.copy()
        obs[:,2] = False
        active,_ = gate.update(v,obs,np.array([t==33]))
        require(not active[0,1:3].any(),"spurious or masked trigger")
        if active[0,0]:
            trace.append(t)
    require(trace == [31,32,34], "windows, veto and clock")
    print("PASS: K parity, swap direction, windows, eligibility, veto and union")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(995).integers(len(SEEDS), size=(4000,len(SEEDS)))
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
    return k.load()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("exp015l-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
