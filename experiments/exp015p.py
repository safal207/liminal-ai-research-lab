"""EXP-015P. Shared admission budget, with or without sender history."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015o as base
from exp015o import j, i, np, require, T, FIELDS

ARCH = j.ROOT / "results/exp015p"
SEEDS = list(range(175000,175160))
STRESS = ("fixed","moving")
CASES = base.CASES + [(m,"original") for m in STRESS]
METHODS = ("memory","pulse4","gate2","auto","repAuto","pooled","personal","shift")
PAIRS = [("personal",b) for b in ("pooled","shift","repAuto","memory","gate2")]
PAIRS += [("pooled",b) for b in ("repAuto","memory")]
DIAG = ("reports","injected","opportunities","grants","decisions","changed",
        "useful_all","useful_pooled","useful_personal","useful_shift",
        "fake_pooled","fake_personal","fake_shift")


def choose(candidates, trust, common, random):
    # All three rules have the same K in every batch, including incomplete votes.
    count = candidates.sum(1)
    k = np.floor(common*count + random[:,8]).astype(int)
    scores = np.stack([np.zeros_like(trust),trust,np.roll(trust,2,axis=1)])
    scores = np.where(candidates,scores,-1.)
    tie = np.broadcast_to(random[:,:8],scores.shape)
    order = np.lexsort((tie,-scores),axis=2)
    selected = order.argsort(axis=2)<k[None,:,None]
    require((selected.sum(2)==k).all() and not (selected & ~candidates).any(),"budget")
    return selected,k


def width(peers):
    count = peers.sum(-1,keepdims=True)-peers
    return np.select([count>=3,count==2,count==1],[2,4,8],default=0)


class PeerClock(base.PeerClock):
    def __init__(self,seeds,detector,mode):
        n = len(seeds)
        super().__init__(n,detector)
        self.mode = mode
        self.timer = np.zeros((6,n,8),int)
        self.t = -1
        self.pool = np.ones(n)
        self.batch = np.zeros((n,8),bool)
        self.ttl = np.zeros((3,n,8),int)
        self.keys = np.stack([np.random.default_rng([s,91]).random((T//4,9))
                              for s in seeds],axis=1)
        if mode in STRESS:
            # Columns 0..7 randomize potential senders, column 8 breaks ties.
            self.source = np.stack([np.random.default_rng([s,92]).random((T,9))
                                    for s in seeds],axis=1)
        self.last = None

    def inject(self,natural):
        if self.mode not in STRESS:
            return np.zeros_like(natural)
        pair = self.source[0 if self.mode=="fixed" else self.t,:,:8].argsort(1)[:,:2]
        swap = (self.source[self.t,:,8]<.5).astype(int)
        idx = np.arange(len(pair))
        a,b = pair[idx,swap],pair[idx,1-swap]
        available = (self.history==0) & ~natural
        src = np.where(available[idx,a],a,b)
        fake = np.zeros_like(natural)
        fake[idx,src] = available[idx,src] & (natural.any(1) | (self.t%36==0))
        return fake

    def decide(self,confirmation,residual,mask):
        self.t += 1
        natural = confirmation & (self.history==0)
        self.fake = self.inject(natural)
        self.onset = natural | self.fake
        plain = self.select(confirmation | self.fake)
        # Reconstruct the same settled outcomes as O without using its trust
        # vector in the pooled budget. Reports due now began eight steps ago.
        r = self.rep
        due = r.remaining==1
        r.update(self.onset,residual,mask)
        valid = due & (r.seen>=5)
        n = valid.sum(1)
        fraction = (valid & (r.total>=r.seen)).sum(1)/np.maximum(n,1)
        self.pool = np.where(n>0,.5*(self.pool+fraction),self.pool)
        require(not (self.batch & self.onset).any(),"duplicate sender")
        self.batch |= self.onset
        self.ttl = np.maximum(0,self.ttl-1)
        self.last = None
        if self.t%4==3:
            chosen,k = choose(self.batch,r.trust,self.pool,self.keys[self.t//4])
            require(not (chosen & (self.ttl>0)).any(),"overlap")
            self.ttl[chosen] = 8
            self.last = (self.batch,k,chosen)
            self.batch = np.zeros_like(self.batch)
        rep = width((self.history>0) & r.accept[0])
        return np.stack([2*(plain>0),plain,rep,*width(self.ttl>0)])


class Audit:
    """Scoring only. Neither schedule nor outcome flags enter the controller."""
    def __init__(self,n):
        self.counts = np.zeros((len(DIAG),n),int)
        self.real = np.zeros((n,8),bool)
        self.fake = np.zeros_like(self.real)

    def record(self,t,clock,worse):
        self.real |= clock.onset & worse[max(0,t-7):t+1].any(0)
        self.fake |= clock.fake
        if clock.last is None:
            return
        batch,k,chosen = clock.last
        if t>=100:
            size = batch.sum(1)
            opportunity = (k>0)&(k<size)
            changed = (chosen[0]!=chosen[1]).any(1)
            self.counts += np.stack([size,self.fake.sum(1),opportunity,k,(size>0),
                                     changed,self.real.sum(1),*(chosen & self.real).sum(2),
                                     *(chosen & self.fake).sum(2)])
        self.real.fill(False)
        self.fake.fill(False)


def simulate(seeds,mode,level,nets):
    n = len(seeds)
    x,mask,labels,events,worse,better = base.draw(seeds,"mixed" if mode in STRESS else mode,level)
    clock = PeerClock(seeds,nets[0],mode)
    audit = Audit(n)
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
        audit.record(t,clock,worse)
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
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats,audit.counts


def self_test(nets):
    for mode,level in (("mixed","original"),("stable","weak")):
        seeds = [611,612]
        ref = base.simulate(seeds,mode,level,nets)
        out = simulate(seeds,mode,level,nets)
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[:5],expected[[0,1,2,3,5]],rtol=0,atol=1e-10),"O scores")
        require(np.array_equal(out[2][:,:5],ref[2][:,[0,1,2,3,5]]),"O activity")
        require(not out[3][1].any(),"clean stream")
    for mode in STRESS:
        seeds = [611,612]
        out = simulate(seeds,mode,"original",nets)
        single = simulate(seeds[:1],mode,"original",nets)
        require((out[3][1]>0).all(),"synthetic messages")
        for a,b in zip(out,single):
            require(np.allclose(a[...,0],b[...,0],atol=1e-10,rtol=0),"seed isolation")
    votes = np.arange(8)[None,:]<2
    trust = np.arange(8)[None,:]/8
    keys = np.arange(9)[None,:]/10
    selected,k = choose(votes,trust,np.array([.5]),keys)
    require(k[0]==1 and selected[0,0,0] and selected[1,0,1],"ranking")
    require(width(selected)[0,0,0]==0 and width(selected)[0,0,1]==8,"exclude self")
    c = PeerClock([611],nets[0],"stable")
    for t in range(9):
        c.decide(votes if not t else ~np.ones_like(votes),np.zeros_like(trust),np.ones_like(votes))
        require(c.pool[0]==(1 if t<8 else .5),"feedback timing")
        require(bool(c.ttl.any())==(t>=3),"batch timing")
    print("PASS: O parity, seed isolation, injection, quota, ranking, timing, self exclusion")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(999).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"selection.csv").open("w",newline="") as d, \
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
    p.add_argument("--out",type=Path,default=Path("exp015p-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
