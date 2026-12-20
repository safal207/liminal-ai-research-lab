"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015l as lab
from exp015l import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(a, b):
    lab.load()
    for name in ("summary.csv", "activity.csv", "trajectory.csv"):
        require((a/name).read_bytes() == (b/name).read_bytes(), "repeat " + name)
    require(read(a/"activity.csv") == read(lab.ARCH/"activity.csv"), "archive counts")
    blocks = {(m, l, model): [] for m, l in lab.k.CASES for model in lab.METHODS}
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
            e, n, w, t, starts, out, length, fast, seen = (int(row[q]) for q in lab.FIELDS)
            require(16*e+length == 1100 and out <= min(starts,length), "event accounting")
            require(max(w,t) <= n and fast <= seen, "target accounting")
    for mode, level in lab.k.CASES:
        left, right, both = (counts[mode,level,s] for s in ("B","C","D"))
        for q in ("starts","fast_updates","worse_hit","better_hit"):
            require(max(left[q],right[q]) <= both[q] <= left[q]+right[q], "union")

    draws = np.random.default_rng(995).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 210, "comparison count")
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
    require(len(results) == 210, "duplicate rows")

    def better(method,base,metric="all",minimum=1):
        gain,low = results["partial","original",metric,method,base]
        return bool(gain >= minimum and low > 0)

    part = counts["partial","original","C"]
    coverage = 2*part["better_hit"] >= part["targets_each_way"]
    effect = coverage and better("D","B") and better("D","B","early",3)
    standalone = coverage and better("C","A") and better("C","A","early",3)
    combined = effect and better("D","A") and better("D","C")
    print("PASS: frozen inputs, repeated CSVs, counts and 210 paired comparisons")
    print("D vs B:", effect, "C vs A:", standalone, "combined:", combined)
    for method in ("D","C"):
        checks = {"stable starts": all(counts["stable",l,method]["starts"] <= 176
                                       for l in lab.j.LEVELS)}
        for m in ("random","stable","drift"):
            base = "pulse4" if m == "random" else "A"
            checks[m] = all(results[m,l,"all",method,base][0] >= -1 for l in lab.j.LEVELS)
        print(method, checks, "general:", all(checks.values()) and
              (combined if method == "D" else standalone))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
