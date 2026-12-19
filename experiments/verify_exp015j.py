"""Verify the frozen J replay, including bootstrap intervals and decisions."""
import csv
from pathlib import Path
import sys
import exp015j as j
import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(a, b):
    j.load_weights()
    for name in ("summary.csv", "detections.csv", "trajectory.csv"):
        j.require((a/name).read_bytes() == (b/name).read_bytes(), "repeat " + name)
    j.require(read(a/"detections.csv") == read(j.ARCH/"detections.csv"), "detector archive")
    rows = read(a/"trajectory.csv")
    groups = {case: [] for case in j.CASES}
    for r in rows:
        groups[r["mode"], r["level"]].append(r)
    det = read(a/"detections.csv")
    j.require(len(det) == len(groups) == 13, "conditions")
    for d, key in zip(det, j.CASES, strict=True):
        j.require((d["mode"], d["level"]) == key, "group order")
        block = groups[key]
        j.require([int(r["seed"]) for r in block] == j.SEEDS, "paired seeds")
        for field in list(d)[2:]:
            j.require(sum(int(r[field]) for r in block) == int(d[field]), field)
        for r in block:
            events, hits, starts = (int(r[k]) for k in ("events", "hits", "starts"))
            j.require(hits == starts-int(r["outside_starts"]) <= events, "event matching")
            j.require(0 <= int(r["delay_sum"]) <= 15*hits, "delay")
            j.require(int(r["outside_steps"])+16*events == 1100, "window sizes")
            j.require(0 <= int(r["fast_channel_steps"]) <= int(r["channel_steps"]), "activity")
    draws = np.random.default_rng(993).integers(160, size=(4000, 160))
    vals = {}
    actual = read(a/"summary.csv")
    j.require(len(actual) == 108, "comparison count")
    for x, y in zip(actual, read(j.ARCH/"summary.csv"), strict=True):
        for k in ("mode","level","metric","control","steps"):
            j.require(x[k] == y[k], k)
        key = x["mode"], x["level"]
        metric = x["metric"]
        block = groups[key]
        early = 16*sum(int(r["events"]) for r in block)
        count = {"all":176000, "early":early, "outside":176000-early}[metric]
        j.require(int(x["steps"]) == count, "step count")

        def losses(name):
            total = np.array([float(r["all_"+name]) for r in block])
            first = np.array([float(r["early_"+name]) for r in block])
            return {"all":total, "early":first, "outside":total-first}[metric]

        p, q = losses("pulse4"), losses(x["control"])
        gain = 100*(1-p.sum()/q.sum())
        ci = np.percentile(100*(1-p[draws].sum(1)/q[draws].sum(1)), [2.5, 97.5])
        expected = [p.sum()/count, q.sum()/count, gain, *ci]
        for r in (x, y):
            observed = [float(r[k]) for k in ("pulse4_mse","control_mse","gain_pct","low_pct","high_pct")]
            j.require(np.allclose(observed, expected, rtol=0, atol=1e-10), str(key))
        vals[key, metric, x["control"]] = (gain, ci[0])
    j.require(len(vals) == 108, "duplicate comparisons")
    print("Replay PASS: 2080 paired condition runs and 108 comparisons")

    def passed(mode, level):
        for metric in ("all", "early"):
            gain, low = vals[(mode, level), metric, "memory"]
            if gain < 3 or low <= 0:
                return False
        return vals[("stable", level), "all", "memory"][0] >= -1

    results = {level: passed("random", level) for level in j.LEVELS}
    results["partial"] = passed("partial", "original")
    results["drift_safe"] = all(vals[("drift", l), "all", "memory"][0] >= -1 for l in j.LEVELS)
    print(results, "general screen:", all(results.values()))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
