"""Replay EXP-015B-H from a checkout. Requires Python 3.12 and NumPy 2.3.5."""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "exp015h"
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(letter, *args):
    source = ROOT / "experiments" / f"exp015{letter}.py"
    return subprocess.check_output([sys.executable, "-B", str(source), *args],
                                   cwd=ROOT, text=True).strip()


def check_sources():
    targets = {"experiments/exp015h.py", "results/exp015h/EXP-015H-PROTOCOL.md"}
    for line in (ARCHIVE / "FROZEN.sha256").read_text().splitlines():
        digest, name = line.split()
        targets.remove(name)
        data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(data).hexdigest() == digest, name)
    require(not targets, "incomplete manifest")


def check_archive(out):
    require((out / "gates.csv").read_text() == (ARCHIVE / "gates.csv").read_text(),
            "gate counts differ")
    deltas = []
    actual = (out / "summary.csv").read_text().splitlines()
    expected = (ARCHIVE / "summary.csv").read_text().splitlines()
    require(len(actual) == 229 and actual[0] == expected[0], "summary schema")
    rows = zip(csv.reader(actual[1:]), csv.reader(expected[1:]), strict=True)
    for i, (a, b) in enumerate(rows, 2):
        require(a[:5] == b[:5] and len(a) == len(b) == 10, f"keys at {i}")
        for x, y in zip(a[5:], b[5:]):
            delta = abs(float(x) - float(y))
            require(delta <= TOL, f"summary line {i}: {x} vs {y}")
            if delta:
                deltas.append(delta)
    print(f"H: 228 comparisons, {len(deltas)} numeric differences, "
          f"max abs delta {max(deltas, default=0):.4g}")


def check_trajectories(out):
    groups = {}
    with (out / "trajectory.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            group = groups.setdefault((r["scenario"], r["metric"]), {})
            seed = int(r["seed"])
            require(seed not in group, "duplicate trajectory")
            group[seed] = r
    require(len(groups) == 30 and all(set(g) == set(range(78000, 78160))
                                      for g in groups.values()), "seed coverage")
    tests = {}
    with (out / "summary.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["scenario"], r["metric"]
            group = groups[key].values()
            count = sum(int(t["steps"]) for t in group)
            require(count == int(r["steps"]), f"step count {key}")
            for name, result in [("method", "mse"), ("baseline", "baseline_mse")]:
                mse = math.fsum(float(t[r[name]]) for t in group) / count
                require(abs(mse - float(r[result])) <= TOL, f"{key} {result}")
            gain = 100 * (1 - float(r["mse"]) / float(r["baseline_mse"]))
            require(abs(gain - float(r["relative_gain_pct"])) <= TOL, f"gain {key}")
            if r["method"] == "guarded_field" and r["baseline"] == "local":
                tests[key] = gain, float(r["ci_low_pct"])
    checks = {}
    for metric in ("all", "switch16"):
        gain, low = tests["switch", metric]
        checks["switch/" + metric] = gain >= 3 and low > 0
    for scenario in ("stable", "gaps", "correlated"):
        checks[scenario] = tests[scenario, "all"][0] >= -1
    print("H scientific screen:", checks)
    require({k for k, ok in checks.items() if not ok} == {"switch/all", "stable"},
            "unexpected screen result")


def check_pilots(index, outputs):
    for letter, actual in outputs.items():
        section = index.split("## EXP-015" + letter.upper() + "\n", 1)[1]
        expected = section.split("```text\n", 1)[1].split("```", 1)[0]
        for x, y in zip(actual.split(), expected.split(), strict=True):
            if x != y:
                # The C pilot also prints an unrounded floating-point gain.
                require(abs(float(x) - float(y)) <= TOL, f"stdout {letter}: {x} vs {y}")
        print(f"{letter.upper()}: archived output reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h-only", action="store_true")
    args = parser.parse_args()
    check_sources()
    print(run("h", "--self-test"))
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "a", Path(tmp) / "b"
        for out in (a, b):
            run("h", "--out", str(out))
        for name in ("summary.csv", "gates.csv", "trajectory.csv"):
            require((a / name).read_bytes() == (b / name).read_bytes(), name)
        check_archive(a)
        check_trajectories(a)
    if not args.h_only:
        index = (ROOT / "results" / "EXP-013-015-INDEX.md").read_text(encoding="utf-8")
        check_pilots(index, {letter: run(letter) for letter in "bcdefg"})
    print("Replay PASS. Scientific screen FAIL as archived.")


if __name__ == "__main__":
    main()
