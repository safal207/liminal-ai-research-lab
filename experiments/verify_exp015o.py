"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015o as lab
from exp015o import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def aggregate(records):
    for mode,level in lab.CASES:
        group = [r for r in records if r["mode"]==mode and r["level"]==level]
        counts = [sum(int(r[k]) for r in group) for k in lab.DIAG[:-1]]
        trust = sum(float(r[lab.DIAG[-1]]) for r in group)/len(group)
        yield [mode,level,*counts,format(trust,".10f")]


def verify(a, b):
    lab.load()
    import hashlib
    for line in (lab.ARCH/"OUTPUTS.sha256").read_text().splitlines():
        digest,name = line.split()
        require(hashlib.sha256((a/name).read_bytes()).hexdigest()==digest, name)
    records = read(a/"reputation.csv")
    keys = [(m,l,s) for m,l in lab.CASES for s in lab.SEEDS]
    for r,key in zip(records,keys,strict=True):
        require((r["mode"],r["level"],int(r["seed"]))==key,"diagnostic key")
        sent,blocked,rotate,ok,fail,skip,restored,pending = [int(r[k]) for k in lab.DIAG[:-1]]
        require(sent==ok+fail+skip+pending and 0<=pending<=8,"report partition")
        require(0<=restored<=min(ok,blocked) and max(blocked,rotate)<=sent,"credit")
        require(0<=float(r["mean_final_trust"])<=1,"trust range")
    with (lab.ARCH/"witnesses.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    require(rows[0]==["mode","level",*lab.DIAG],"headers")
    require(rows[1:]==[list(map(str,row)) for row in aggregate(records)],"witness archive")
    for name in ("summary.csv", "activity.csv", "trajectory.csv", "reputation.csv"):
        require((a/name).read_bytes() == (b/name).read_bytes(), "repeat " + name)
    require(read(a/"activity.csv") == read(lab.ARCH/"activity.csv"), "archive counts")
    blocks = {(m, l, model): [] for m, l in lab.CASES for model in lab.METHODS}
    for r in read(a/"trajectory.csv"):
        blocks[r["mode"], r["level"], r["method"]].append(r)
    counts = {}
    for d, key in zip(read(a/"activity.csv"), blocks, strict=True):
        require((d["mode"], d["level"], d["method"]) == key, "keys")
        group = blocks[key]
        require([int(r["seed"]) for r in group] == lab.SEEDS, "seed coverage")
        totals = {field:sum(int(r[field]) for r in group) for field in lab.FIELDS}
        require(all(int(d[field]) == totals[field] for field in lab.FIELDS), "totals")
        counts[key] = totals
        for row in group:
            e, n, starts, out, length, fast, seen, fresh, wrong, a2, b4, c8, *hist = (
                int(row[q]) for q in lab.FIELDS)
            require(16*e+length == 1100 and out <= min(starts,length), "event accounting")
            require(sum(hist)==n and fresh <= n-hist[-1] and wrong <= n, "latency bins")
            require(fast <= seen and starts <= fast, "updates")
            if key[2] != "pulse4":
                require(starts <= a2+b4+c8 <= fast, "sources")
            if key[2] in ("gate2","rep2"):
                require(b4+c8==0,"wrong source")
            if key[2] == "memory":
                require(fast==0,"memory accelerated")

    draws = np.random.default_rng(998).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 312, "comparison count")
    for x, y in zip(actual, read(lab.ARCH/"summary.csv"), strict=True):
        keys = ("mode","level","metric","method","control","steps")
        require(all(x[q] == y[q] for q in keys), "summary keys")
        m, l, metric, method, base, steps = [x[q] for q in keys]
        count = counts[m,l,method]["events"]*16
        size = {"all":176000, "early":count, "outside":176000-count}[metric]
        require(int(steps) == size, "denominator")

        def losses(name):
            g = blocks[m,l,name]
            all_steps = np.array([float(r["total"]) for r in g])
            early = np.array([float(r["early"]) for r in g])
            return {"all":all_steps, "early":early, "outside":all_steps-early}[metric]

        p, q = losses(method), losses(base)
        gain = 100*(1-p.sum()/q.sum())
        ci = np.percentile(100*(1-p[draws].sum(1)/q[draws].sum(1)), [2.5,97.5])
        for r in (x,y):
            obs = [float(r[v]) for v in ("mse","control_mse","gain_pct","low_pct","high_pct")]
            require(np.allclose(obs, [p.sum()/size,q.sum()/size,gain,*ci], atol=1e-10,rtol=0),
                    "archive or bootstrap mismatch")
        results[m,l,metric,method,base] = (gain,ci[0])
    require(len(results) == 312, "duplicate rows")

    def gain(mode,level,base,metric="all"):
        return results[mode,level,metric,"repAuto",base][0]

    def starts(method):
        return counts["stable","weak",method]["starts"]

    def lag(mode,method):
        r = counts[mode,"original",method]
        return (sum(t*r["lag"+str(t)] for t in range(16))+16*r["miss"])/r["targets"]

    for mode in ("mixed","random"):
        print(mode, "lag", {m:lag(mode,m) for m in lab.METHODS})
    checks = {
        "half": starts("auto")>0 and 2*starts("repAuto")<=starts("auto"),
        "absolute": all(counts["stable",l,"repAuto"]["starts"]<=176 for l in lab.j.LEVELS),
        "quiet": all(gain(m,l,"memory")>=-1 for m in ("stable","drift") for l in lab.j.LEVELS),
        "switch": all(gain(m,"original","auto",mtr)>=-1 for m in ("mixed","random")
                      for mtr in ("all","early")),
        "latency": all(lag(m,"repAuto")<=lag(m,"auto")+1 for m in ("mixed","random")),
        "identity": starts("repAuto")<starts("rotate") and gain("stable","weak","rotate")>0
                    and gain("mixed","original","rotate")>=-1
    }
    print("PASS: frozen inputs, four repeated CSVs, counts and 312 paired comparisons")
    print(checks, "recommend:",all(checks.values()))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
