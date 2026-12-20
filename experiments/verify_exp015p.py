"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015p as lab
from exp015p import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def selection(folder):
    records = read(folder/"selection.csv")
    keys = [(m,l,s) for m,l in lab.CASES for s in lab.SEEDS]
    for r,key in zip(records,keys,strict=True):
        require((r["mode"],r["level"],int(r["seed"]))==key,"diagnostic key")
        sent,fake,op,k,packets,changed,good,*selected = [int(r[q]) for q in lab.DIAG]
        require(0<=changed<=op<=packets<=275 and packets<=sent<=8*packets,"packages")
        require(0<=k<=sent and 0<=fake<=sent and 0<=good<=sent,"reports")
        require(key[0] in lab.STRESS or fake==0,"unexpected insertion")
        for a,b in zip(selected[:3],selected[3:]):
            require(max(0,k+good-sent)<=a<=min(k,good),"useful reports")
            require(max(0,k+fake-sent)<=b<=min(k,fake),"inserted reports")
    draws = np.random.default_rng(999).integers(160,size=(4000,160))
    totals = {(r["mode"],r["level"],r["method"],int(r["seed"])):float(r["total"])
              for r in read(folder/"trajectory.csv") if r["method"] in ("personal","pooled")}
    rows = []
    for mode,level in lab.CASES:
        group = [r for r in records if r["mode"]==mode and r["level"]==level]
        v = {q:np.array([int(r[q]) for r in group]) for q in lab.DIAG}
        row = dict(mode=mode,level=level,**{q:int(a.sum()) for q,a in v.items()})
        row["changed_seeds"] = int((v["changed"]>0).sum())
        delta_loss = np.array([totals[mode,level,"personal",s]-totals[mode,level,"pooled",s]
                               for s in lab.SEEDS])
        row["lower_loss_seeds"] = int((delta_loss < -1e-12).sum())
        row["higher_loss_seeds"] = int((delta_loss > 1e-12).sum())
        if mode not in ("stable","drift"):
            n = v["grants"]
            den = n[draws].sum(1)
            require((den>0).all(),"empty sample")
            for control in ("pooled","shift"):
                delta = v["useful_personal"]-v["useful_"+control]
                ci = np.percentile(100*delta[draws].sum(1)/den,[2.5,97.5])
                for suffix,val in zip(("pp","low","high"),(100*delta.sum()/n.sum(),*ci)):
                    row[control+"_"+suffix] = float(val)
        rows.append(row)
    return rows


def write_selection(folder,output):
    rows = selection(folder)
    with output.open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify(a, b):
    lab.load()
    import hashlib
    for line in (lab.ARCH/"OUTPUTS.sha256").read_text().splitlines():
        digest,name = line.split()
        require(hashlib.sha256((a/name).read_bytes()).hexdigest()==digest, name)
    scores = {}
    for r,y in zip(selection(a),read(lab.ARCH/"selection.csv"),strict=True):
        require(all(str(val)==y[q] for q,val in r.items()),"selection archive")
        scores[r["mode"],r["level"]] = r
    for name in ("summary.csv", "activity.csv", "trajectory.csv", "selection.csv"):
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

    draws = np.random.default_rng(999).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 315, "comparison count")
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
    require(len(results) == 315, "duplicate rows")

    def decision(mode):
        r = scores[mode,"original"]
        print(mode,r)
        changed = 0
        for personal,pooled in zip(blocks[mode,"original","personal"],
                                   blocks[mode,"original","pooled"],strict=True):
            changed += abs(float(personal["total"])-float(pooled["total"]))>1e-12
        print("trajectories with different total loss",changed)
        return r

    fixed,moving = decision("fixed"),decision("moving")
    gain,low = results["fixed","original","all","personal","pooled"]
    checks = {
        "opportunity": fixed["opportunities"]>=200 and fixed["changed_seeds"]>=50,
        "precision": fixed["pooled_pp"]>=2 and fixed["pooled_low"]>0,
        "specificity": fixed["shift_low"]>0 and fixed["pooled_pp"]>moving["pooled_pp"],
        "forecast": bool(gain>=.5 and low>0),
        "transfer": all(results[m,l,"all","personal","pooled"][0]>=-1
                        for m,l in lab.CASES if m!="fixed"),
        "stable": all(counts["stable",l,"personal"]["starts"]<=176 for l in lab.j.LEVELS)
    }
    print("PASS: frozen inputs, four repeated CSVs, selection and 315 paired comparisons")
    print(checks, "recommend:",all(checks.values()))


if __name__ == "__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--selection":
        write_selection(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        verify(Path(sys.argv[1]), Path(sys.argv[2]))
