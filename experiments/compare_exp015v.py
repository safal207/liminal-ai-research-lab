"""Audit the two byte-exact numerical profiles. Neither simulation is modified."""
import argparse
import csv
from itertools import zip_longest
from pathlib import Path
import math

ARCH = Path(__file__).resolve().parents[1] / "results/exp015v"
FLOAT = {
    "seeds.csv": {"full", "repeat_loss", "quiet", "alpha_sum"},
    "trace.csv": {"flow_loss", "scrambled_loss", "council_alpha"},
    "scores.csv": {"gain_pct", "low_pct", "high_pct"},
}


def compare(source, replay, name):
    """Report differences in the last digits, keeping keys and counts exact."""
    changed, largest = 0, {}
    with (source/name).open(newline="") as a, (replay/name).open(newline="") as b:
        left, right = csv.reader(a), csv.reader(b)
        fields = next(left)
        if fields != next(right):
            raise ValueError(f"{name} header mismatch")
        for idx, (x, y) in enumerate(zip_longest(left, right), 2):
            if not x or not y or len(x) != len(y) or len(x) != len(fields):
                raise ValueError(f"{name} row mismatch at {idx}")
            if x == y:
                continue
            changed += 1
            for key, old, new in zip(fields, x, y):
                if old == new:
                    continue
                if key not in FLOAT[name]:
                    raise ValueError(f"{name} unexpected difference at {idx} in {key}")
                delta = abs(float(old)-float(new))
                if not math.isfinite(delta):
                    raise ValueError("nonfinite difference")
                largest[key] = max(largest.get(key, 0), delta)
    print(name, "rows with last-digit changes", changed, "max absolute differences", largest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("replay", type=Path)
    p.add_argument("tables", type=Path)
    args = p.parse_args()
    for file in ("models.json", "observer.csv"):
        if (ARCH/file).read_bytes() != (args.tables/file).read_bytes():
            raise ValueError(file)
    for file in ("trace.csv", "seeds.csv"):
        compare(args.archive, args.replay, file)
    compare(ARCH, args.tables, "scores.csv")
