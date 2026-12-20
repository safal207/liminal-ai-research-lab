"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015k as k
from exp015k import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(a, b):
    k.load()
    for name in ("summary.csv", "activity.csv", "trajectory.csv"):
        require((a/name).read_bytes() == (b/name).read_bytes(), "repeat " + name)
    require(read(a/"activity.csv") == read(k.ARCH/"activity.csv"), "archive counts")
    blocks = {(m, l, model): [] for m, l in k.CASES for model in k.METHODS}
    for r in read(a/"trajectory.csv"):
        blocks[r["mode"], r["level"], r["method"]].append(r)
    counts = {}
    for d, key in zip(read(a/"activity.csv"), blocks, strict=True):
        require((d["mode"], d["level"], d["method"]) == key, "keys")
        group = blocks[key]
        require([int(r["seed"]) for r in group] == k.SEEDS, "seed coverage")
        totals = {field:sum(int(r[field]) for r in group) for field in k.COUNTERS}
        require(all(int(d[field]) == totals[field] for field in k.COUNTERS), "totals")
        counts[key] = totals
        for row in group:
            e, h, t, n, c, starts, out, length, fast, seen = (int(row[q]) for q in k.COUNTERS)
            require(16*e+length == 1100 and h <= e and h <= starts-out, "event accounting")
            require(t <= min(e,c) and c <= n and fast <= seen, "target accounting")
    for mode, level in k.CASES:
        u, v = (counts[mode,level,s] for s in ("multi","broadcast"))
        require(all(u[q]==v[q] for q in ("any_hits","starts","outside_starts")), "matched starts")
        require(u["fast_updates"] <= v["fast_updates"], "scope")

    draws = np.random.default_rng(994).integers(160, size=(4000, 160))
    results = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 300, "comparison count")
    for x, y in zip(actual, read(k.ARCH/"summary.csv"), strict=True):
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
    require(len(results) == 300, "duplicate rows")

    def better(mode,metric,base,minimum):
        gain,low = results[mode,"original",metric,"multi",base]
        return bool(gain >= minimum and low > 0)

    part = counts["partial","original","multi"]
    checks = {
        "partial": all(better("partial",w,b,3) for w in ("all","early")
                       for b in ("memory","pulse4")) and 2*part["covered"] >= part["targets"],
        "selectivity": better("partial","all","broadcast",1),
        "group benefit": better("block","all","local",1),
        "stable starts": all(counts["stable",l,"multi"]["starts"] <= 176 for l in k.j.LEVELS)
    }
    for m in ("random","stable","drift"):
        base = "pulse4" if m == "random" else "memory"
        checks[m] = all(results[m,l,"all","multi",base][0] >= -1 for l in k.j.LEVELS)
    print("PASS: frozen inputs, repeated CSVs, counts and 300 paired comparisons")
    print(checks, "general:", all(checks.values()))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
