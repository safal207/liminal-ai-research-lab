"""Regenerate all preregistered EXP-015U contrasts and audit the passive observer."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import exp015u as lab
from exp015u import require

N = len(lab.SEEDS)
DRAW = np.random.default_rng(1004).integers(N, size=(4000, N))
FILES = ("OUTPUTS.sha256", "scores.csv", "contexts.csv", "usage.csv")
HEADER = ("mode", "level", "window", "control", "steps", "council_mse", "control_mse",
          "gain_pct", "low_pct", "high_pct", "wins", "ties", "losses")
COLUMNS = ("mode", "level", "group", *lab.STATS)


def read(path, tag, fields):
    rows = np.genfromtxt(path, names=True, dtype=None, delimiter=",", encoding="utf-8")
    require(list(rows.dtype.names) == [*lab.KEY, tag, *fields], "field names")
    for field in fields:
        require(np.isfinite(rows[field]).all() and (rows[field] >= 0).all(), field)
    return rows


def write(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            require(len(row) == len(fields), "row length")
            writer.writerow([format(x, ".12g") if isinstance(x, (float, np.floating)) else x for x in row])


def validate(d, c, steps):
    require((d["seed"] == np.array(lab.SEEDS)[:, None]).all() and
            (c["seed"] == np.array(lab.SEEDS)[:, None]).all(), "pairing")
    require((d["method"] == lab.METHODS).all() and (c["group"] == lab.GROUPS).all(), "order")
    require((d["alpha_sum"] <= 1100+1e-10).all(), "bounded mixing")
    require((d["quiet"]+d["repeat_loss"] <= d["full"]+1e-10).all(), "windows")
    require((c["steps"].sum(1) == 1100).all() and
            (c["repeat_steps"].sum(1) == steps).all(), "step totals")
    require((c["repeat_steps"] <= c["steps"]).all(), "repeat subset")
    require((c["minority_right"]+c["minority_tied"] <= c["steps"]).all() and
            (c["minority_weight"] <= c["steps"]).all(), "minority counts")
    cut = sum(c[f] for f in ("cold","unchanged","better","tied","worse"))
    require((cut[:, :3] == c["steps"][:, :3]).all() and (cut[:, 3] == 0).all(), "cuts")
    for method in lab.METHODS[-4:]:
        u = lab.METHODS.index(method)
        require(np.allclose(c[method].sum(1), d["full"][:, u], rtol=0, atol=1e-9), "full")
        require(np.array_equal(c[method][:, 3], c["equal"][:, 3]), "unanimity")
        if method in ("pooled","council"):
            require(np.allclose(c["repeat_"+method].sum(1), d["repeat_loss"][:, u],
                                rtol=0, atol=1e-9), "repeat")
    if steps == 0:
        require((d["repeat_loss"] == 0).all(), "stationary")


def analyze(src, out):
    lab.load()
    out.mkdir(parents=True, exist_ok=True)
    hashes = "".join(hashlib.sha256((src/f).read_bytes()).hexdigest()+"  "+f+"\n"
                     for f in ("contexts.csv", "seeds.csv"))
    (out/FILES[0]).write_bytes(hashes.encode())
    np.savetxt(out/"indices.csv", DRAW+1, fmt="%d", delimiter=",")
    data = read(src/"seeds.csv", "method", lab.FIELDS)
    groups = read(src/"contexts.csv", "group", lab.STATS)
    require(len(data) == 33600 and len(groups) == 13440, "raw counts")
    scores, diagnosis, usage = [], [], []
    for level in lab.j.LEVELS:
        for mode in lab.t.MODES:
            d = data[(data["level"] == level) & (data["mode"] == mode)].reshape(N, -1)
            c = groups[(groups["level"] == level) & (groups["mode"] == mode)].reshape(-1, N).T
            steps = 16*max(0, len(lab.t.switches(0, mode))-1)
            validate(d, c, steps)
            for k, g in enumerate(lab.GROUPS):
                diagnosis.append([mode, level, g, *[c[f][:, k].sum() for f in lab.STATS]])
            usage.append([mode, level, *(d["alpha_sum"].mean(0)/1100)])
            for window, size in (("full",1100), ("repeat_loss",steps), ("quiet",700)):
                if not size:
                    continue
                x = d[window]
                total = x.sum(0)
                require((total > 0).all(), "nonzero reference")
                # The same trajectory draws are used for every method, regime and window.
                boot = np.stack([col[DRAW].sum(1) for col in x.T])
                bounds = np.quantile(100*(1-boot[-1]/boot[:-1]), [.025, .975], axis=1)
                for k, base in enumerate(lab.METHODS[:-1]):
                    delta = (x[:,k]-x[:,-1])/size
                    scores.append([mode, level, window, base, size*N, total[-1]/(size*N),
                                   total[k]/(size*N), 100*(1-total[-1]/total[k]), *bounds[:,k],
                                   (delta > lab.EPS).sum(), (abs(delta) <= lab.EPS).sum(),
                                   (delta < -lab.EPS).sum()])
    require((len(scores), len(diagnosis), len(usage)) == (540,84,21), "output counts")
    write(out/FILES[1], HEADER, scores)
    write(out/FILES[2], COLUMNS, diagnosis)
    write(out/FILES[3], ["mode","level",*lab.METHODS], usage)
    main = {r[3]:r for r in scores if r[:3] == ["p20","original","repeat_loss"]}
    conflict = [k for k in ("equal","pooled","random") if main[k][7] < .10 or main[k][8] <= 0]
    benefit = [k for k in lab.METHODS[:6] if main[k][7] < (2 if k == "global_both" else 0)
               or main[k][8] <= 0]
    safety = [r[:3] for r in scores if r[3] == "global_both" and
              r[2] in ("full","quiet") and r[7] < -1]
    require(len(main) == 9, "primary controls")
    print("PASS 540 paired contrasts, 84 context partitions, trust bounds and event totals")
    print("Conflict misses", conflict, "benefit misses", benefit)
    print("Transfer misses", safety)
    print("Adopt", not (conflict or benefit or safety))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(), lab.ARCH.resolve()), "scratch only")
    analyze(args.raw, args.out)
    if args.check:
        for name in FILES:
            require((args.out/name).read_bytes() == (lab.ARCH/name).read_bytes().replace(b"\r\n", b"\n"),
                    name)
        print("PASS archived checksums and tables")
