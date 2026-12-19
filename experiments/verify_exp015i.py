"""Check archived EXP-015I against two replay directories and frozen screen."""
import csv
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "results" / "exp015i"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def verify(a, b):
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        expected, path = line.split()
        raw = (ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == expected, path)
    for name in ("summary.csv", "activity.csv", "trajectory.csv"):
        require((a/name).read_bytes() == (b/name).read_bytes(), "repeat " + name)
    require(read(a/"activity.csv") == read(ARCH/"activity.csv"), "activation counts")
    groups = {}
    for row in read(a/"trajectory.csv"):
        key = row["scenario"], row["metric"]
        group = groups.setdefault(key, {})
        seed = int(row["seed"])
        require(seed not in group, "duplicate")
        group[seed] = row
    require(all(set(group) == set(range(91000, 91160)) for group in groups.values()), "seeds")
    vals = {}
    actual = read(a/"summary.csv")
    require(len(actual) == 224, "summary length")
    for x, y in zip(actual, read(ARCH/"summary.csv"), strict=True):
        for k in ("scenario", "metric", "method", "baseline", "steps"):
            require(x[k] == y[k], k)
        for k in ("mse", "baseline_mse", "gain_pct", "low_pct", "high_pct"):
            require(abs(float(x[k])-float(y[k])) <= 1e-10, k)
        group = groups[x["scenario"], x["metric"]].values()
        count = sum(int(t["steps"]) for t in group)
        require(int(x["steps"]) == count, "step count")
        for model, result in (("method", "mse"), ("baseline", "baseline_mse")):
            mse = math.fsum(float(t[x[model]]) for t in group)/count
            require(abs(mse-float(x[result])) <= 1e-10, result)
        gain = 100*(1-float(x["mse"])/float(x["baseline_mse"]))
        require(abs(gain-float(x["gain_pct"])) <= 1e-10, "gain")
        if x["method"] == "budget":
            vals[x["baseline"], x["scenario"], x["metric"]] = gain, float(x["low_pct"])

    def screen(base, threshold, metrics):
        passed = True
        for metric in metrics:
            gain, low = vals[base, "switch", metric]
            passed &= gain >= threshold and low > 0
        for scenario in ("stable", "gaps", "correlated"):
            passed &= vals[base, scenario, "all"][0] >= -1
        return passed

    print("Repeatability and archived values PASS")
    print("H criteria vs local:", screen("local", 3, ("all", "switch16")))
    print("Budget criteria:", all(screen(b, 1, ("all",)) for b in ("pulse6", "pulse4")))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
