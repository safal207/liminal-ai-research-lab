"""EXP-015O: delayed witness validation for neighbour-gated recovery."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015n as base
from exp015n import prev, j, i, np, require, T, draw, CASES, FIELDS

ARCH = j.ROOT / "results/exp015o"
SEEDS = list(range(163000,163160))
METHODS = ("memory","pulse4","gate2","auto","rep2","repAuto","rotate")
PAIRS = [("repAuto",b) for b in METHODS if b!="repAuto"] + [
    ("rep2","gate2"),("rep2","memory")]
DIAG = ("reports","blocked","rotated_blocked","success","failure","insufficient",
        "restored","pending","mean_final_trust")


class Reputation:
    def __init__(self,n):
        self.trust = np.ones((n,8))
        self.remaining = np.zeros((n,8),int)
        self.seen = np.zeros_like(self.remaining)
        self.total = np.zeros_like(self.trust)
        self.accept = np.zeros((2,n,8),bool)
        self.counts = np.zeros((7,n),int)

    def update(self, onset, residual, mask):
        # t+1 ... t+8 only. A 10-step witness lifetime precludes overlap.
        waiting = self.remaining>0
        require(not (waiting & onset).any(),"overlapping evidence")
        obs = waiting & mask
        self.total += np.where(obs,residual**2,0.)
        self.seen += obs
        due = self.remaining==1
        scored = due & (self.seen>=5)
        ok = scored & (self.total >= self.seen)
        before = self.trust >= .6
        self.trust = np.where(scored,.5*self.trust+.5*ok,self.trust)
        restored = ~before & (self.trust>=.6)
        self.remaining = np.where(onset,8,self.remaining-waiting)
        self.total[onset] = 0
        self.seen[onset] = 0
        # Freeze permission for this report, including extensions.
        current = self.trust >= .6
        grants = np.stack([current,np.roll(current,2,axis=1)])
        self.accept = np.where(onset,grants,self.accept)
        self.counts += np.stack([onset,onset & ~grants[0],onset & ~grants[1],
                                 ok,scored & ~ok,due & ~scored,restored]).sum(2)

    def diagnostics(self):
        pending = (self.remaining>0).sum(1)
        require(np.array_equal(self.counts[0],self.counts[3:6].sum(0)+pending),"reports")
        return [*self.counts,pending,self.trust.mean(1)]


class PeerClock(base.PeerClock):
    def __init__(self,n,detector):
        super().__init__(n,detector)
        self.rep = Reputation(n)
        self.timer = np.zeros((5,n,8),int)

    def decide(self,confirmation,residual,mask):
        onset = confirmation & (self.history==0)
        plain = self.select(confirmation)
        self.rep.update(onset,residual,mask)
        peers = (self.history>0) & self.rep.accept
        count = peers.sum(2,keepdims=True)-peers
        own, shifted = np.select([count>=3,count==2,count==1],[2,4,8],default=0)
        return np.stack([2*(plain>0),plain,2*(own>0),own,shifted])

    def update(self, residual, mask):
        c = self.control
        prev_vote = c.previous
        reliable = c.slow <= .65
        denom = np.maximum(mask.sum(1),1)
        sign = np.abs((np.sign(residual)*mask).sum(1))/denom
        size = (np.abs(residual)*mask/np.sqrt(c.slow+.1)).sum(1)/denom
        veto = (sign>=.75) & (size>=2)
        old, fire = c.update(residual,mask)
        selected = self.decide(prev_vote & c.previous & self.was_reliable,residual,mask)
        self.was_reliable = reliable
        # M's fixed-window tests are read before any cooldown. Timers below
        # are independent, including when a peer signal arrives mid-window.
        win = self.windows
        win.update(residual,mask,veto)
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
        launch = candidate & eligible & (self.timer==0)
        self.timer[launch] = 18
        fast = (self.timer>14) & eligible
        np.maximum(self.timer-1,0,out=self.timer)
        sources = np.where(launch,selected,0)
        zero = np.zeros_like(mask)
        return (np.stack([zero,old[2,:,None]&mask,*fast]),
                np.stack([zero,fire[:,None]&mask,*launch]),
                np.stack([zero,zero,*sources]))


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
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats,clock.rep.diagnostics()


def self_test(nets):
    for mode,level in (("mixed","original"),("stable","weak"),("random","strong")):
        seeds = [511,512]
        ref = base.simulate(seeds,mode,level,nets)
        out = simulate(seeds,mode,level,nets)
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[:4],expected[[0,4,5,8]],rtol=0,atol=1e-10),"N scores")
        require(np.array_equal(out[2][:,:4],ref[2][:,[0,4,5,8]]),"N activity")
    r = Reputation(1)
    vote = np.arange(8)[None,:]==0
    none = np.zeros_like(vote)
    mask = ~none
    for target,visible,expected in [(0,8,.5),(3,4,.5),(3,8,.75)]:
        prior = r.trust[0,0]
        r.update(vote,np.full((1,8),100.),mask)
        granted = prior>=.6
        for t in range(8):
            require(r.trust[0,0]==prior,"premature settlement")
            r.update(none,np.full((1,8),target),mask if t<visible else none)
        require(r.trust[0,0]==expected and r.accept[0,0,0]==granted,"credit assignment")
        require(r.accept[1,0,0],"rotation")
    require(r.counts[:,0].tolist()==[3,2,0,1,1,1,1],"blocked recovery")
    c = PeerClock(1,nets[0])
    widths = c.decide(vote,none,mask)
    require(not widths[:,:,0].any() and widths[:,0,1].tolist()==[2,8,2,8,8],"self vote")
    print("PASS: N parity, delayed evidence, missingness, recovery, rotation, self exclusion")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(998).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"reputation.csv").open("w",newline="") as d, \
         (folder/"summary.csv").open("w",newline="") as f, \
         (folder/"activity.csv").open("w",newline="") as g, \
         (folder/"trajectory.csv").open("w",newline="") as h:
        out,act,raw = [csv.writer(handle,lineterminator="\n") for handle in (f,g,h)]
        out.writerow(["mode","level","metric","method","control","steps","mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        act.writerow(["mode","level","method",*FIELDS])
        raw.writerow(["mode","level","method","seed","total","early",*FIELDS])
        audit = csv.writer(d,lineterminator="\n")
        audit.writerow(["mode","level","seed",*DIAG])
        for mode,level in CASES:
            total,early,stats,diag = simulate(SEEDS,mode,level,nets)
            for seed,row in zip(SEEDS,zip(*diag),strict=True):
                audit.writerow([mode,level,seed,*row])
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
    p.add_argument("--out",type=Path,default=Path("exp015o-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
