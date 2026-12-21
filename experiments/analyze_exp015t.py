"""Rebuild EXP-015T estimates from paired CSV rows without rerunning the clock."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import exp015t as lab
from exp015t import require

N = len(lab.SEEDS)
IDX = np.random.default_rng(1003).integers(N, size=(4000, N))
FILES = ("OUTPUTS.sha256", "scores.csv", "diagnosis.csv", "contrast.csv")
SCORE = ("mode level switches old_mse both_mse memory_mse gain_pct low_pct high_pct "
         "old_early both_early early_gain early_low early_high old_cov both_cov "
         "delta_pp cov_low cov_high old_wrong both_wrong pre_or_stable post useful safe").split()
DIAG = ["mode", "level", "method", "gap", "targets", *lab.COUNTS]
CONTRAST = "level gain_diff_pp gain_low gain_high cov_diff_pp cov_low cov_high".split()


def read(path, fields):
    data = np.genfromtxt(path, names=True, dtype=None, delimiter=",", encoding="utf-8")
    require(list(data.dtype.names) == [*lab.KEY, *fields], "columns")
    for field in fields:
        x = data[field]
        require(np.isfinite(x).all() and (x >= 0).all(), field)
    return data


def write(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            require(len(row) == len(header), "row length")
            writer.writerow(row)


def select(data, mode, level, methods, width=1):
    g = data[(data["mode"] == mode) & (data["level"] == level)].reshape(N, len(methods), width)
    require((g["seed"] == np.array(lab.SEEDS)[:, None, None]).all(), "seed pairing")
    require((g["method"] == np.array(methods)[None, :, None]).all(), "method pairing")
    return g


def rollup(data, mode, level, totals, steps, diag):
    k = steps.shape[1]
    ev = select(data, mode, level, lab.METHODS[1:], k)
    require((ev["ordinal"] == np.arange(1, k+1)).all(), "event numbering")
    require((ev["step"] == steps[:, None]).all(), "steps")
    require((ev["gap"] == np.diff(steps, axis=1, prepend=steps[:, :1])[:, None]).all(), "gaps")
    require(np.allclose(ev["early"].sum(2), totals["early"][:, 1:], rtol=0, atol=1e-10), "loss")
    require((ev["new"] <= ev["hit"]).all() and (ev["hit"] <= 4).all() and
            (ev["wrong"] <= 4).all(), "hit counts")
    require(((4-ev["hit"])*16 <= ev["lag"]).all() and (ev["lag"] <= 64).all(), "delay")
    require((sum(ev[f] for f in lab.COUNTS[4:]) + ev["new"] == 4).all(), "first blockers")
    repeat = ev[:, :, 1:]
    for u, method in enumerate(lab.METHODS[1:]):
        rows = repeat[:, u]
        for gap in (["all", *lab.GAPS] if mode == "jitter" else ["all"]):
            sub = rows if gap == "all" else rows[rows["gap"] == gap]
            require(sub.size == N * (k-1 if gap == "all" else 1), "gap support")
            diag.append([mode, level, method, gap, sub.size*4,
                         *[sub[field].sum() for field in lab.COUNTS]])
    return tuple(repeat[f].mean(axis=2) * 25 for f in ("hit", "wrong"))


def estimate(x):
    return np.r_[x.mean(0)[None, ...], x[IDX].mean(1)]


def bounds(samples):
    return [samples[0], *np.quantile(samples[1:], [.025, .975])]


def gains(loss):
    means = estimate(loss[:, 1:])
    require((means[:, 0] > 0).all(), "positive reference")
    return 100 * (1 - means[:, 1] / means[:, 0])


def analyze(raw, out):
    lab.load()
    out.mkdir(parents=True, exist_ok=True)
    hashes = "".join(hashlib.sha256((raw/p).read_bytes()).hexdigest() + "  " + p + "\n"
                     for p in ("events.csv", "seeds.csv"))
    (out / FILES[0]).write_bytes(hashes.encode())
    np.savetxt(out/"indices.csv", IDX+1, fmt="%d", delimiter=",")
    data = read(raw/"seeds.csv", lab.TOTALS)
    events = read(raw/"events.csv", lab.EVENT)
    levels = lab.j.LEVELS
    require(len(data) == N*len(lab.MODES)*len(levels)*3, "seed count")
    require(len(events) == N*sum(len(lab.switches(0, m)) for m in lab.MODES)*len(levels)*2,
            "event count")
    rows, diag, contrasts, useful, safety = [], [], [], {}, {}
    for level in levels:
        paired = {}
        for mode in lab.MODES:
            seeds = select(data, mode, level, lab.METHODS)[:, :, 0]
            steps = np.stack([lab.switches(seed, mode) for seed in lab.SEEDS])
            k = steps.shape[1]
            require((seeds["loss"] >= seeds["early"]).all(), "early subset")
            require((seeds["pre"] + seeds["post"] <= seeds["starts"]).all(), "quiet subset")
            loss = seeds["loss"]
            mem, old, both = loss.mean(0) / 1100
            gain = gains(loss)
            row = [mode, level, k, old, both, mem, *bounds(gain)]
            candidate = seeds[:, 2]
            safe = gain[0] >= -1
            if k:
                cov, wrong = rollup(events, mode, level, seeds, steps, diag)
                es = seeds["early"]
                early = gains(es)
                delta = estimate(cov[:, 1] - cov[:, 0])
                paired[mode] = (gain, estimate(cov[:, 1]))
                row += [*es[:, 1:].mean(0)/(16*k), *bounds(early), *cov.mean(0),
                        *bounds(delta), *wrong.mean(0)]
                pre, post = candidate["pre"].sum(), candidate["post"].sum()
                ok = all(v[0] >= 2 and bounds(v)[1] > 0 for v in (gain, early))
                ok = ok and cov[:, 1].mean() >= 65
                useful[mode, level] = bool(ok)
                safe = safe and pre <= 48 and post <= 64 and wrong[:, 1].mean() <= 5
                row += [pre, post, int(ok)]
            else:
                require((seeds["early"] == 0).all(), "stable")
                starts = candidate["starts"].sum()
                safe = safe and starts <= 176 and both <= 1.01*mem
                row += [""]*12 + [starts, "", ""]
            safety[mode, level] = bool(safe)
            rows.append([*row, int(safe)])
        a, b = paired["jitter"], paired["p40"]
        contrasts.append([level, *bounds(a[0]-b[0]), *bounds(a[1]-b[1])])
    write(out/FILES[1], SCORE, rows)
    write(out/FILES[2], DIAG, diag)
    write(out/FILES[3], CONTRAST, contrasts)
    print("PASS raw pairing, totals, timing, binary partitions and matched resampling")
    print("Primary benefit", useful["jitter", "original"])
    print("Original benefit misses", [m for (m, l), ok in useful.items() if l == "original" and not ok])
    print("Safety misses", [key for key, ok in safety.items() if not ok])
    print("Transfer", all(safety.values()) and all(ok for (_, l), ok in useful.items() if l == "original"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(), lab.ARCH.resolve()), "scratch output only")
    analyze(args.raw, args.out)
    if args.check:
        for name in FILES:
            require((args.out/name).read_bytes() == (lab.ARCH/name).read_bytes().replace(b"\r\n", b"\n"),
                    name)
        print("PASS exact archived aggregates and raw hashes")
