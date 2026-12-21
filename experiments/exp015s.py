"""EXP-015S. Two-by-two intervention on detector context and witness eligibility."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015r as r
from exp015m import Windows
from exp015r import np, require, T
import observe_exp015s as observer

ARCH = r.j.ROOT / "results/exp015s"
SEEDS = list(range(211000,211160))
CASES = [("cycle",l) for l in r.j.LEVELS] + r.base.CASES
FACTORS = ("old","both","score","prior")
FIELDS = ("loss","early","events","targets","hits","lag_sum","wrong","starts","fast",
          "pre_starts","post_starts","active_loss","second_hits")
EVENT_FIELDS = ("targets","hits","lag_sum","wrong","new_hits","early")


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest,path = line.split()
        raw = (r.j.ROOT/path).read_bytes().replace(b"\r\n",b"\n")
        require(hashlib.sha256(raw).hexdigest()==digest,path)
    return r.load()


def evidence(win,slow):
    # At t, the last included observation is t-3. Exclude the current vote
    # and a two-step buffer. The original memory itself is never reset.
    idx = (win.t-3-np.arange(24))%32
    n = win.seen[idx].sum(0)
    mean = win.err[idx].sum(0)/np.maximum(1,n)
    stale = (slow>.65) & (n>=16) & (mean<=.25)
    return stale,mean


class Detector(r.i.Membrane):
    def update(self,residual,mask):
        # The auxiliary pulse4 arm is not evaluated here. Keep the veto and
        # underlying EMA exactly as in R and only replace the witness vote.
        slow = self.slow
        out = super().update(residual,mask)
        replace = self.replace
        if replace.any():
            err = residual**2
            score = r.i.predict(self.detector,r.i.features(
                err[replace],self.fast[replace],self.recent[replace]))
            n = np.maximum(1,mask.sum(1))
            sign = np.abs((np.sign(residual)*mask).sum(1))/n
            size = (np.abs(residual)*mask/np.sqrt(slow+.1)).sum(1)/n
            allowed = mask & ~((sign>=.75)&(size>=2))[:,None]
            self.previous[replace] = (score>=.80) & allowed[replace]
        return out


class Clock(r.PeerClock):
    def __init__(self,seeds,detector,mode,arms=("both",)):
        # Duplicate the same seeds for each arm, including admission randomness.
        super().__init__(list(seeds)*len(arms),detector,mode)
        n = len(seeds)
        self.control = Detector(n*len(arms),detector)
        self.score = np.repeat([a in ("both","score") for a in arms],n)[:,None]
        self.prior = np.repeat([a in ("both","prior") for a in arms],n)[:,None]

    def update(self,residual,mask):
        stale,mean = evidence(self.windows,self.control.slow)
        self.control.replace = stale & self.score
        self.control.recent = mean
        output = super().update(residual,mask)
        # R reads this flag on the NEXT step, before accepting a pair.
        self.was_reliable |= stale & self.prior
        return output


def methods(mode):
    arms = FACTORS if mode=="cycle" else FACTORS[:2]
    return ["memory"]+[p+"_"+a for p in ("adaptive","global") for a in arms]


def simulate(seeds,mode,level,nets):
    names = methods(mode)
    n = len(seeds)
    arms = FACTORS if mode=="cycle" else FACTORS[:2]
    clock = Clock(seeds,nets[0],mode,arms)
    x,mask,y,events,worse,better = r.draw(seeds,mode,level)
    shape = (T,len(names),n)
    loss = np.zeros(shape)
    memory = np.ones((*shape[1:],8))
    fast = np.zeros((*shape,8),bool)
    starts = np.zeros_like(fast)
    for t in range(T):
        pred = r.i.forecast(x[t],mask[t],memory,nets[1])
        loss[t] = (pred-y[t].T)**2
        residual = x[t]-y[t]
        active,launched,_ = clock.update(np.tile(residual,(len(arms),1)),
                                         np.tile(mask[t],(len(arms),1)))
        # R returns adaptive last and global at position 5.
        fast[t,1:] = active[[-1,5]].reshape(-1,n,8)
        starts[t,1:] = launched[[-1,5]].reshape(-1,n,8)
        rate = np.where(fast[t],.50,.15)
        memory = np.where(mask[t],memory+rate*(residual**2-memory),memory)
    require(not (fast & ~mask[:,None]).any() and not (starts & ~fast).any(),"visibility")
    require(np.isfinite(loss).all(),"loss")
    result = {k:np.zeros(shape[1:],dtype=float if k in ("loss","early","active_loss") else int)
              for k in FIELDS}
    result["loss"] = loss[100:].sum(0)
    result["starts"] = starts[100:].any(-1).sum(0)
    result["fast"] = fast[100:].sum((0,3))
    if mode=="cycle":
        result["pre_starts"] = starts[100:400].any(-1).sum(0)
        result["post_starts"] = starts[800:].any(-1).sum(0)
        result["active_loss"] = loss[400:800].sum(0)
    by_switch = []
    for t,col in zip(*np.where(events)):
        improved = better[t,col]
        active = fast[t:t+16,:,col]
        reached = active[:,:,improved]
        hits = reached.any(0)
        lag = np.where(hits,reached.argmax(0),16)
        wrong = (active.any(0)&worse[t,col]).sum(1)
        new = (starts[t:t+16,:,col].any(0)&improved).sum(1)
        early = loss[t:t+16,:,col].sum(0)
        m = hits.sum(1)
        result["events"][:,col] += 1
        result["targets"][:,col] += improved.sum()
        result["hits"][:,col] += m
        result["lag_sum"][:,col] += lag.sum(1)
        result["wrong"][:,col] += wrong
        result["early"][:,col] += early
        if mode=="cycle":
            if t==440:
                result["second_hits"][:,col] = m
            for u,name in enumerate(names):
                by_switch.append((level,t,name,seeds[col],improved.sum(),m[u],
                                  lag[u].sum(),wrong[u],new[u],early[u]))
    require((result["events"]==events.sum(0)).all(),"event coverage")
    return result,by_switch


def self_test(nets):
    seeds = [911,912]
    for mode,level in (("cycle","original"),("moving","original"),("stable","weak")):
        scores,_ = simulate(seeds,mode,level,nets)
        ref = r.simulate(seeds,mode,level,nets)
        for name,old in (("memory",0),("adaptive_old",-1),("global_old",5)):
            u = methods(mode).index(name)
            for k,idx in (("loss",0),("early",1)):
                require(np.allclose(scores[k][u],ref[idx][old],atol=1e-10,rtol=0),"R "+k)
            for k,idx in (("starts",2),("fast",5),("wrong",8)):
                require(np.array_equal(scores[k][u],ref[2][idx,old]),"R "+k)
        if mode=="cycle":
            rows = observer.observe(seeds,level,nets[0],Clock,"both")
            require(rows[1]["reached"]==scores["second_hits"][2].sum(),"isolated observer")
            require(sum(x["reached"] for x in rows)==scores["hits"][2].sum(),"all events")
    win = Windows(1)
    win.t = 32
    win.seen[:] = 1
    win.err[:] = .20
    win.err[30:] = 99
    slow = np.ones((1,8))
    require(evidence(win,slow)[0].all(),"buffer")
    win.seen[6:16] = 0
    require(not evidence(win,slow)[0].any(),"missing history")
    print("PASS: R controls, separate observer, historical buffer and missingness")


def run(folder,nets):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"seeds.csv").open("w",newline="") as a, (folder/"events.csv").open("w",newline="") as b:
        out,trail = [csv.writer(f,lineterminator="\n") for f in (a,b)]
        out.writerow(["mode","level","method","seed",*FIELDS])
        trail.writerow(["level","step","method","seed",*EVENT_FIELDS])
        for mode,level in CASES:
            result,switches = simulate(SEEDS,mode,level,nets)
            for u,name in enumerate(methods(mode)):
                for col,seed in enumerate(SEEDS):
                    out.writerow([mode,level,name,seed,*[result[k][u,col] for k in FIELDS]])
            trail.writerows(switches)
            print(mode,level,flush=True)
    rows = []
    for cls,name in ((r.PeerClock,"adaptive_old"),(Clock,"adaptive_both")):
        rows.extend(observer.observe(SEEDS,"original",nets[0],cls,name))
    observer.write(rows,folder/"observer.csv")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("exp015s-output"))
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    nets = load()
    self_test(nets)
    if not args.self_test:
        run(args.out,nets)
