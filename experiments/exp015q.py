"""EXP-015Q. Global, local and one-bit intergroup witness sharing."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015p as base
from exp015p import j, i, np, require, T, FIELDS, CASES, STRESS

ARCH = j.ROOT / "results/exp015q"
SEEDS = list(range(187000,187160))
METHODS = ("memory","pulse4","gate2","auto","repAuto","global","local","hybrid",
           "crossed","globalR","localR","hybridR")
PAIRS = [("local","global"),("hybrid","global"),("hybrid","local"),
         ("local","crossed"),("globalR","global"),("localR","local"),
         ("hybridR","hybrid"),("localR","globalR"),("hybridR","globalR"),
         ("global","gate2")]
DIAG = ("active_sender_steps","local_width_diff","hybrid_width_diff","identity_global",
        "identity_local","identity_hybrid","local_start_diff","hybrid_start_diff",
        "local_update_diff","hybrid_update_diff","identity_global_update",
        "identity_local_update","identity_hybrid_update")
GROUP = np.arange(8)//4
CROSSED = (np.arange(8)//2)%2
NEAR = (GROUP[:,None]==GROUP[None,:]).astype(int)
ALT = (CROSSED[:,None]==CROSSED[None,:]).astype(int)
LOOKUP = np.array([0,8,4,2,2,2,2,2])


def route(peers):
    # Leading axis 0 is pooled, 1 uses personal history. Each source sends
    # to the same group, then hybrid adds one bit from the other group.
    within = peers @ NEAR
    total = peers.sum(-1,keepdims=True)
    near = within-peers
    remote = total>within
    local = LOOKUP[near]
    hybrid = LOOKUP[near+remote]
    crossed = LOOKUP[peers[0] @ ALT-peers[0]]
    return local,hybrid,crossed


class PeerClock(base.PeerClock):
    def __init__(self,seeds,detector,mode):
        super().__init__(seeds,detector,mode)
        self.timer = np.zeros((len(METHODS)-2,len(seeds),8),int)
        self.stats = np.zeros((len(DIAG),len(seeds)),int)

    def decide(self,confirmation,residual,mask):
        g2,auto,rep,global0,global1,_ = super().decide(confirmation,residual,mask)
        peers = self.ttl[:2]>0
        local,hybrid,crossed = route(peers)
        if self.t>=100:
            self.stats[:6] += np.stack([peers[0],local[0]!=global0,hybrid[0]!=global0,
                                       global0!=global1,local[0]!=local[1],
                                       hybrid[0]!=hybrid[1]]).sum(-1)
        return np.stack([g2,auto,rep,global0,local[0],hybrid[0],crossed,
                         global1,local[1],hybrid[1]])


def simulate(seeds,mode,level,nets):
    n = len(seeds)
    x,mask,labels,events,worse,better = base.base.draw(seeds,"mixed" if mode in STRESS else mode,level)
    clock = PeerClock(seeds,nets[0],mode)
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
    for index,(a,b) in enumerate(((6,5),(7,5),(6,5),(7,5),(9,5),(10,6),(11,7)),6):
        arr = started if index<8 else updates
        clock.stats[index] = (arr[100:,a]!=arr[100:,b]).sum((0,2))
    return loss[100:].sum(0),(loss*windows[:,None,:]).sum(0),stats,clock.stats


def self_test(nets):
    bits = ((np.arange(256)[:,None]>>np.arange(8))&1).astype(bool)
    local,hybrid,crossed = route(np.stack([bits,bits[::-1]]))
    full = base.width(bits)
    def size(n):
        return [0,8,4,2][min(n,3)]
    for t,b in enumerate(bits):
        for r in range(8):
            incoming = [a for a in range(8) if b[a] and a!=r]
            near = sum(a//4==r//4 for a in incoming)
            alt = sum((a//2)%2==(r//2)%2 for a in incoming)
            expected = (size(len(incoming)),size(near),size(near+(len(incoming)>near)),size(alt))
            require((full[t,r],local[0,t,r],hybrid[0,t,r],crossed[t,r])==expected,
                    "routing or self exclusion")
    require((local[1]==local[0,::-1]).all() and (hybrid[1]==hybrid[0,::-1]).all(),"R")
    for mode,level in (("block","original"),("split","original"),("fixed","original"),
                       ("stable","weak")):
        seeds = [711,712]
        ref = base.simulate(seeds,mode,level,nets)
        out = simulate(seeds,mode,level,nets)
        controls = [0,1,2,3,4,5,9]
        for actual,expected in zip(out[:2],ref[:2]):
            require(np.allclose(actual[controls],expected[:7],rtol=0,atol=1e-10),"P scores")
        require(np.array_equal(out[2][:,controls],ref[2][:,:7]),"P activity")
        if mode=="fixed":
            one = simulate(seeds[:1],mode,level,nets)
            for a,b in zip(out,one):
                require(np.allclose(a[...,0],b[...,0],atol=1e-10,rtol=0),"seed isolation")
    print("PASS: all 256 sender sets x 8 recipients, P controls and seed isolation")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(1000).integers(len(SEEDS), size=(4000,len(SEEDS)))
    with (folder/"routing.csv").open("w",newline="") as d, \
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
    p.add_argument("--out",type=Path,default=Path("exp015q-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        run(args.out,frozen)
