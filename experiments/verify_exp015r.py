"""Verify the archive against two full runs and evaluate the frozen criteria."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015r as lab
from exp015r import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def phases(folder):
    records = read(folder/"phases.csv")
    keys = [(l,p,m,s,b-a) for l in lab.j.LEVELS for p,a,b in lab.PHASES
            for m in lab.METHODS for s in lab.SEEDS]
    confidence = {}
    groups = {}
    for r,key in zip(records,keys,strict=True):
        l,p,m,s,n = key
        require((r["level"],r["phase"],r["method"],int(r["seed"]),int(r["steps"]))==key,
                "phase coverage")
        loss,t,f,h = float(r["loss"]),int(r["starts"]),int(r["fast"]),int(r["confident"])
        require(0<=loss<np.inf and 0<=t<=min(n,f) and f<=8*n and 0<=h<=n,"phase data")
        require(confidence.setdefault((l,p,s),h)==h,"inconsistent common trust")
        groups.setdefault((l,p,m),[]).append((loss,t,f,h,n))
    for r in read(folder/"trajectory.csv"):
        if r["mode"]!="cycle":
            continue
        idx = int(r["seed"])-lab.SEEDS[0]
        parts = [groups[r["level"],p,r["method"]][idx] for p,_,_ in lab.PHASES]
        require(abs(sum(x[0] for x in parts)-float(r["total"]))<1e-9,"phase loss")
        for u,field in ((1,"starts"),(2,"fast")):
            require(sum(x[u] for x in parts)==int(r[field]),"phase "+field)
        require(int(r["events"])==10 and int(r["targets"])==40,"cycle switches")
    for key,group in groups.items():
        total,starts,fast,conf,steps = [sum(x) for x in zip(*group)]
        yield [*key,steps,total/steps,starts,1000*starts/steps,fast,conf,100*conf/steps]


HEADER = ["level","phase","method","steps","mse","starts","starts_per_1000",
          "fast","confident","confident_pct"]


def write_phases(folder,output):
    with output.open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(phases(folder))


def verify(a,b,portable=False):
    lab.load()
    require(a.resolve()!=b.resolve(),"provide separate replay directories")
    recorded = {p:h for h,p in (line.split() for line in
                (lab.ARCH/"OUTPUTS.sha256").read_text().splitlines())}
    names = ("summary.csv","activity.csv","trajectory.csv","phases.csv")
    require(set(recorded)==set(names),"missing output hash")
    for name in names:
        raw = (a/name).read_bytes()
        require(raw==(b/name).read_bytes(),"repeat "+name)
        if not portable:
            require(hashlib.sha256(raw).hexdigest()==recorded[name],"output hash "+name)
    rows = {}
    for actual,stored in zip(phases(a),read(lab.ARCH/"phases.csv"),strict=True):
        require(tuple(actual[:3])==tuple(stored[x] for x in HEADER[:3]),"phase key")
        require(np.allclose(actual[3:],[float(stored[x]) for x in HEADER[3:]],
                            rtol=0,atol=1e-10),"phase data mismatch")
        rows[tuple(actual[:3])] = dict(zip(HEADER,actual))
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
            if key[2]=="protected8":
                require(a2+b4==0,"wrong long window")
            if key[2]=="adaptive":
                require(b4==0,"wrong adaptive window")
            if key[2] in ("gate2","protected2"):
                require(b4+c8==0,"wrong source")
            if key[2] == "memory":
                require(fast==0,"memory accelerated")

    draws = np.random.default_rng(1001).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 432, "comparison count")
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
    expected = {(m,l,metric,u,v) for m,l in lab.CASES for u,v in lab.PAIRS
                for metric in (("all",) if m in ("stable","drift") else ("all","early","outside"))}
    require(set(results)==expected,"comparison coverage")


    def lag(m,method):
        r = counts[m,"original",method]
        return (sum(t*r["lag"+str(t)] for t in range(16))+16*r["miss"])/r["targets"]

    def effect(method,control="global",metric="all",mode="mixed",level="original"):
        return results[mode,level,metric,method,control]

    def achieved(method,metric,minimum):
        gain,low = effect(method,metric=metric)
        return bool(gain>=minimum and low>0)

    print("PASS: frozen inputs, repeated CSVs, 81 phase summaries, 432 paired comparisons")
    print("archive comparison:", "numeric" if portable else "exact output hashes")
    for mode in ("mixed","random","cycle"):
        print(mode,"lag",{a:round(lag(mode,a),5) for a in lab.METHODS})
    passes = {}
    for a in ("adaptive","protected2"):
        checks = {
            "all": achieved(a,"all",1),
            "early": achieved(a,"early",2),
            "lag": lag("mixed",a)<=lag("mixed","global")-.5,
            "stable": all(counts["stable",l,a]["starts"]<=176 for l in lab.j.LEVELS),
            "return": all(rows[l,p,a]["starts_per_1000"]<=1 for l in lab.j.LEVELS
                          for p in ("before","after")),
            "quiet_error": all(effect(a,"memory",mode=m,level=l)[0]>=-1
                               for m in ("stable","drift") for l in lab.j.LEVELS),
            "transfer": all(effect(a,mode=m,level=l)[0]>=-1 for m,l in lab.CASES
                            if (m,l)!=("mixed","original")),
            "active": rows["original","active",a]["mse"]<rows["original","active","global"]["mse"]
        }
        passes[a] = all(checks.values())
        print(a,checks,"passes:",passes[a])
    ref = counts["stable","weak","protected2"]["starts"]
    shift = (passes["adaptive"] and effect("adaptive","protected2")[0]>=-.5
             and ref>0 and 2*counts["stable","weak","adaptive"]["starts"]<=ref)
    print("added value of switching:",bool(shift))
    if shift:
        print("recommend adaptive")
    elif passes["protected2"]:
        print("recommend protected2")
    elif not passes["adaptive"]:
        print("keep global")
    else:
        print("adaptive passed the system screen, specific switching criterion unmet")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a",type=Path)
    parser.add_argument("b",type=Path)
    parser.add_argument("--phases",action="store_true",help="write phase aggregates from a to b")
    parser.add_argument("--portable",action="store_true",help="numerical archive comparison only")
    args = parser.parse_args()
    if args.phases:
        write_phases(args.a,args.b)
    else:
        verify(args.a,args.b,args.portable)
