"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015q as lab
from exp015q import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def routing(folder):
    records = read(folder/"routing.csv")
    keys = [(m,l,s) for m,l in lab.CASES for s in lab.SEEDS]
    for r,key in zip(records,keys,strict=True):
        require((r["mode"],r["level"],int(r["seed"]))==key,"diagnostic key")
        values = [int(r[q]) for q in lab.DIAG]
        require(all(0<=a<=8800 for a in values),"routing bounds")
        require(values[2]<=values[1],"hybrid width mismatches")
    for mode,level in lab.CASES:
        group = [r for r in records if r["mode"]==mode and r["level"]==level]
        yield [mode,level,*[sum(int(r[q]) for r in group) for q in lab.DIAG]]


def write_routing(folder,output):
    with output.open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["mode","level",*lab.DIAG])
        w.writerows(routing(folder))


def verify(a, b):
    lab.load()
    import hashlib
    for line in (lab.ARCH/"OUTPUTS.sha256").read_text().splitlines():
        digest,name = line.split()
        require(hashlib.sha256((a/name).read_bytes()).hexdigest()==digest, name)
    with (lab.ARCH/"routing.csv").open(newline="") as f:
        rows = list(csv.reader(f))
    require(rows[0]==["mode","level",*lab.DIAG],"headers")
    require(rows[1:]==[list(map(str,row)) for row in routing(a)],"routing archive")
    for name in ("summary.csv", "activity.csv", "trajectory.csv", "routing.csv"):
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
            if key[2] in ("gate2",):
                require(b4+c8==0,"wrong source")
            if key[2] == "memory":
                require(fast==0,"memory accelerated")

    draws = np.random.default_rng(1000).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 450, "comparison count")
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
    require(len(results) == 450, "duplicate rows")

    # Symmetric differences of update sets obey both a size bound and parity.
    for r in read(a/"routing.csv"):
        key = (r["mode"],r["level"])
        index = int(r["seed"])-lab.SEEDS[0]
        for field,u,v in (("local_update_diff","local","global"),
                          ("hybrid_update_diff","hybrid","global"),
                          ("identity_global_update","globalR","global"),
                          ("identity_local_update","localR","local"),
                          ("identity_hybrid_update","hybridR","hybrid")):
            p,q = [int(blocks[(*key,m)][index]["fast"]) for m in (u,v)]
            d = int(r[field])
            require(abs(p-q)<=d<=p+q and (p+q-d)%2==0,"update discrepancy")

    def lag(mode,method):
        r = counts[mode,"original",method]
        return (sum(t*r["lag"+str(t)] for t in range(16))+16*r["miss"])/r["targets"]

    def compare(m,method,control="global",metric="all",level="original"):
        return results[m,level,metric,method,control]

    print("PASS: frozen inputs, four repeated CSVs, routing and 450 paired comparisons")
    modes = ("mixed","random","block","split")
    for m in modes:
        print(m,"lag",{a:round(lag(m,a),5) for a in ("global","local","hybrid","crossed")})
    for a in ("local","hybrid"):
        gain,low = compare("mixed",a)
        checks = {
            "primary": bool(gain>=.5 and low>0),
            "transfer": all(compare(m,a,level=l)[0]>=-1 for m,l in lab.CASES
                            if (m,l)!=("mixed","original")),
            "early": all(compare(m,a,metric="early")[0]>=-1 for m in modes),
            "lag": all(lag(m,a)<=lag(m,"global")+1 for m in modes),
            "stable": all(counts["stable",l,a]["starts"]<=176 for l in lab.j.LEVELS)
        }
        if a=="hybrid":
            checks["vs_local"] = bool(compare("mixed",a,"local")[1]>0)
        print(a,checks,"recommend:",all(checks.values()))
    gain,low = compare("block","local","crossed")
    print("layout:",bool(gain>=.5 and low>0 and gain>compare("split","local","crossed")[0]))


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--routing":
        write_routing(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))
