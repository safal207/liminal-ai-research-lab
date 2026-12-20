"""Verify the archive against two full runs and evaluate the frozen criteria."""
import csv
from pathlib import Path
import sys
import exp015n as lab
from exp015n import np, require


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(a, b):
    lab.load()
    # The sole packaging fix after the lock was the default output folder.
    import hashlib
    src = Path(lab.__file__).read_bytes().replace(b"\r\n", b"\n")
    locked = src.replace(b'default=Path("exp015n-output")', b'default=Path("exp015l-output")')
    require(hashlib.sha256(locked).hexdigest() == "2f200f0cea2a381a700f0ecd0f4317e77eae74bc4c324b7700e2abe7670af5fa",
            "locked calculation changed")
    for name in ("summary.csv", "activity.csv", "trajectory.csv"):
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
            if key[2] in ("gate8","C8"):
                require(a2+b4==0,"wrong source")
            if key[2] in ("A2","gate2"):
                require(b4+c8==0,"wrong source")
            if key[2] in ("B4","gate4"):
                require(a2+c8==0,"wrong source")

    draws = np.random.default_rng(997).integers(160, size=(4000, 160))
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

    def primary(control,metric,threshold):
        gain,low = results["mixed","original",metric,"auto",control]
        return bool(gain >= threshold and low>0)

    print("PASS: frozen inputs, repeated CSVs, counts and 312 paired comparisons")
    checks = {"vs C8": all(primary("C8",m,3) for m in ("all","early")),
              "vs memory": primary("memory","all",0),
              "adaptive": all(primary(b,"all",1) for b in ("gate2","gate4","gate8")),
              "stable starts": all(counts["stable",l,"auto"]["starts"] <= 176
                                   for l in lab.j.LEVELS)}
    for mode,base in [("stable","memory"),("drift","memory"),("partial","C8"),
                      ("random","pulse4"),("mixed","C8")]:
        checks[mode] = all(results[mode,l,"all","auto",base][0] >= -1
                           for l in lab.j.LEVELS if mode!="mixed" or l!="original")
    print(checks, "general:", all(checks.values()))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
