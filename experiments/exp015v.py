"""EXP-015V. Causal vote order vs matched histograms and shuffled histories."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import exp015u as u
from exp015u import t, j, T, require, first_failure, EPS

ARCH = j.ROOT / "results/exp015v"
TRAIN = list(range(246000, 246096))
SEEDS = list(range(247000, 247160))
CASES = [(mode, level) for level in j.LEVELS for mode in t.MODES]
CAL = [(mode, level) for mode, level in CASES if mode in ("p20", "jitter", "stable")]
CONDITIONS = ("now", "counts", "recent", "shuffled", "flow")
METHODS = (*u.METHODS, *CONDITIONS[:-1], "scrambled", "flow")
KEY = u.KEY
FIELDS = u.FIELDS
CUTS = ("constant", "same_features", "same_forecast", "better", "tied", "worse")
STATS = (*CUTS, "flow_loss", "scrambled_loss", "flow_alpha", "recent_alpha", "council_alpha")
DEPTH, MIN_LEAF = 7, 512
BITS = np.array([1, 2, 4], np.uint8)
VOTE = (np.arange(8)[:, None] & BITS) > 0
MAJORITY = VOTE.sum(1) >= 2


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (j.ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    require(not set(TRAIN).intersection(SEEDS + u.SEEDS) and
            not set(SEEDS).intersection(u.SEEDS), "seed overlap")
    return u.load()


def trajectory(seeds, nets, mode, level):
    x, mask, y, steps = t.draw(seeds, mode, level)
    pred, alpha = u.replay(seeds, nets, x, mask, y)[:2]
    return pred, alpha, y, steps


def histogram(states, size):
    """Previous size rows, excluding the current one. T=100 is the first scored row."""
    out = {}
    for k in range(8):
        prefix = np.vstack((np.zeros((1, states.shape[1]), int), (states == k).cumsum(0)))
        out[f"h{size}_{k}"] = prefix[100:-1] - prefix[100-size:-size-1]
    require((sum(out.values()) == size).all(), "histogram size")
    for bit, name in zip(BITS, u.OBS):
        out[f"n{size}_{name}"] = sum(out[f"h{size}_{k}"] for k in range(8) if k & bit)
    out[f"majority{size}"] = sum(out[f"h{size}_{k}"] for k in range(8) if MAJORITY[k])
    return out


def dynamics(history):
    """Six completed joint votes and the current one, ordered oldest to newest."""
    votes = VOTE[history].astype(np.int8)
    delta = np.diff(votes, axis=-2)
    change = delta.sum(-1)
    majority = MAJORITY[history]
    choice = majority[..., -1:]
    # Lengths of continuing runs, including the current row. A dissenter has zero.
    def streak(match):
        return np.logical_and.accumulate(match[..., ::-1], axis=-1).sum(-1)

    duration = streak(majority == choice)
    lengths = np.stack([streak(votes[..., k] == choice) for k in range(3)], -1)
    leaders = lengths == lengths.max(-1, keepdims=True)
    return {
        "direction": 3 + change.sum(-1),
        "flips": np.abs(delta).sum((-2, -1)),
        "joint": (np.abs(change) >= 2).sum(-1),
        "persistence": duration,
        "leaders": (leaders * BITS).sum(-1),
        **{f"run_{name}": lengths[..., k] for k, name in enumerate(u.OBS)}
    }


def permute(h, seeds):
    # Independent random keys for each past row, time and trajectory. Keep joint
    # votes intact, the current vote fixed, and the same permutations across modes.
    keys = np.stack([np.random.default_rng([s, 105]).random((len(h), 6)) for s in seeds], 1)
    p = h.copy()
    p[..., :6] = np.take_along_axis(h[..., :6], keys.argsort(-1), -1)
    require(np.array_equal(np.sort(p[..., :6], -1), np.sort(h[..., :6], -1)) and
            np.array_equal(p[..., 6], h[..., 6]), "shuffle invariant")
    return p


def features(pred, alpha, seeds):
    """Vectorized prefix-only computation. No labels, switch schedule or clock inputs."""
    votes = alpha[:, :, 3:6].astype(np.uint8)
    states = votes @ BITS
    now = {name: votes[100:, :, k] for k, name in enumerate(u.OBS)}
    now["state"] = states[100:]
    now["gap"] = np.minimum(20, np.floor(10*np.abs(pred[100:,:,0]-pred[100:,:,1])))
    counts = {**now, **histogram(states, 32)}
    recent = {**counts, **histogram(states, 6)}
    h = np.lib.stride_tricks.sliding_window_view(states, 7, axis=0)[94:]
    order, placebo = dynamics(h), dynamics(permute(h, seeds))
    variable = (h[..., :6] != h[..., :1]).any(-1)
    altered = np.logical_or.reduce([order[k] != placebo[k] for k in order])
    columns = {k: a.astype(np.uint8, copy=False).ravel()
               for k, a in {**recent, **order}.items()}
    common = {k: columns[k] for k in recent}
    inputs = {"now": {k: columns[k] for k in now},
              "counts": {k: columns[k] for k in counts}, "recent": common,
              "shuffled": {**common, **{k: a.astype(np.uint8).ravel() for k, a in placebo.items()}},
              "flow": columns}
    return inputs, variable, altered


def optimal(a, b):
    # B + w(F-B). Loss relative to B equals b*w^2 - 2*a*w.
    w = np.clip(a/np.maximum(b, 1e-20), 0, 1)
    return w, (2*a-b*w)*w


def grow(x, a, b, depth=0):
    """Greedy bounded least squares. Deterministic feature and threshold tie breaking."""
    w, value = optimal(a.sum(), b.sum())
    best, split = round(float(value), 8), None
    if depth < DEPTH and len(a) >= 2*MIN_LEAF:
        for name, col in x.items():
            n = np.bincount(col).cumsum()[:-1]
            valid = (n >= MIN_LEAF) & (len(a)-n >= MIN_LEAF)
            if not valid.any():
                continue
            left, denom = (np.bincount(col, weights=z).cumsum()[:-1] for z in (a, b))
            score = optimal(left, denom)[1] + optimal(a.sum()-left, b.sum()-denom)[1]
            score = np.where(valid, np.round(score, 8), -np.inf)
            cut = int(np.argmax(score))
            if score[cut] > best:
                best, split = score[cut], (name, cut)
    if split is None:
        return round(float(w), 10)
    name, cut = split
    left = x[name] <= cut
    return [name, cut, *[grow({k: v[pick] for k, v in x.items()}, a[pick], b[pick], depth+1)
                         for pick in (left, ~left)]]


def apply(tree, x):
    result = np.empty(len(next(iter(x.values()))))
    def visit(node, rows):
        if isinstance(node, list):
            name, cut, low, high = node
            left = x[name][rows] <= cut
            visit(low, rows[left])
            visit(high, rows[~left])
        else:
            result[rows] = node
    visit(tree, np.arange(len(result)))
    return result


def calibrate(nets):
    records, a, b = [], [], []
    for mode, level in CAL:
        pred, alpha, y, _ = trajectory(TRAIN, nets, mode, level)
        records.append(features(pred, alpha, TRAIN)[0])
        base, fast = pred[100:,:,0], pred[100:,:,1]
        a.append(((y[100:,:,0]-base)*(fast-base)).ravel())
        b.append(((fast-base)**2).ravel())
        print("calibrate", mode, level, flush=True)
    a, b = np.concatenate(a), np.concatenate(b)
    require(len(a) == 950400, "calibration size")
    trees = {}
    for name in CONDITIONS:
        x = {k: np.concatenate([r[name][k] for r in records]) for k in records[0][name]}
        trees[name] = grow(x, a, b)
    return trees


def predict(pred, alpha, seeds, trees):
    xs, variable, altered = features(pred, alpha, seeds)
    shape = variable.shape
    weights = []
    for method in METHODS[len(u.METHODS):]:
        model, signal = ("flow", "shuffled") if method == "scrambled" else (method, method)
        weights.append(apply(trees[model], xs[signal]).reshape(shape))
    mix = np.stack(weights, -1)
    estimate = (1-mix)*pred[100:,:,0:1] + mix*pred[100:,:,1:2]
    require(np.isfinite(estimate).all() and (mix >= 0).all() and (mix <= 1).all(), "mix bounds")
    return (np.dstack((pred[100:], estimate)), np.dstack((alpha[100:], mix)), variable, altered)


def simulate(seeds, mode, level, nets, trees):
    old, weights, y, steps = trajectory(seeds, nets, mode, level)
    pred, alpha, variable, altered = predict(old, weights, seeds, trees)
    loss = (pred-y[100:])**2
    repeat = np.zeros(variable.shape, bool)
    windows = steps[:, 1:, None] + np.arange(16) - 100
    repeat[windows, np.arange(len(seeds))[:, None, None]] = True
    require((repeat.sum(0) == 16*max(0, steps.shape[1]-1)).all(), "repeat size")
    quiet = np.broadcast_to(((np.arange(100, T) < 400) | (np.arange(100, T) >= 800))[:, None],
                            variable.shape)
    require(not (quiet & repeat).any(), "window overlap")
    totals = [loss.sum(0), (repeat[...,None]*loss).sum(0), (quiet[...,None]*loss).sum(0), alpha.sum(0)]
    rows = [((mode, level, seed, method), tuple(v[c, k] for v in totals))
            for c, seed in enumerate(seeds) for k, method in enumerate(METHODS)]

    # Fixed flow tree, changed order only. Compare bisection with an exhaustive scan.
    changed = np.abs(pred[:,:,-1]-pred[:,:,-2]) > EPS
    delta = loss[:,:,-2]-loss[:,:,-1]
    better = changed & (delta > EPS)
    gates = np.stack([variable, altered, changed, better]).reshape(4, -1)
    cuts = first_failure(gates).reshape(variable.shape)
    require(np.array_equal(cuts == 4, better), "cuts")
    stats = (cuts == 0, cuts == 1, cuts == 2, cuts == 4, (cuts == 3) & (delta >= -EPS),
             (cuts == 3) & (delta < -EPS), loss[:,:,-1], loss[:,:,-2], alpha[:,:,-1],
             alpha[:,:,METHODS.index("recent")], alpha[:,:,METHODS.index("council")])
    trace = []
    for name, window in (("full", np.ones_like(repeat)), ("repeat_loss", repeat), ("quiet", quiet)):
        if not window.any():
            continue
        vectors = [(v*window).sum(0) for v in stats]
        for c, seed in enumerate(seeds):
            trace.append(((mode, level, seed, name), tuple(v[c] for v in vectors)))
    return rows, trace


def self_test(nets):
    a = np.array([[0,0,0,7,7,7,7], [0,7,0,7,0,7,7], [7,7,7,0,0,0,0], [0,1,1,3,7,7,7]])
    signal = dynamics(a)
    for k, expected in {"direction":[6,6,0,6], "flips":[3,15,3,3], "joint":[1,5,1,0],
                        "persistence":[4,2,4,4], "leaders":[7,7,7,1]}.items():
        require(signal[k].tolist() == expected, k)
    require(signal["run_inner"][-1] == 6 and signal["run_boundary"][-1] == 3, "arrival")
    x = {"a": np.repeat(np.array([0,1], np.uint8), MIN_LEAF)}
    target = np.where(x["a"] == 0, -.2, 1.4)
    tree = grow(x, target, np.ones_like(target))
    require(tree == ["a", 0, 0., 1.] and np.array_equal(apply(tree, x), x["a"]), "bounded fit")
    seeds = [1211, 1212]
    obs, m, y, _ = t.draw(seeds, "jitter", "weak")
    obs, m, y = obs[:440], m[:440], y[:440]
    first = u.replay(seeds, nets, obs, m, y)[:2]
    second = obs.copy()
    second[~m] = 77.
    second[426:] += 8
    alt = y.copy()
    alt[425:] -= 7
    changed = u.replay(seeds, nets, second, m, alt)[:2]
    single = u.replay(seeds[:1], nets, obs[:, :1], m[:, :1], y[:, :1])[:2]
    fx, gx, hx = (features(*r, k)[0] for r,k in ((first,seeds),(changed,seeds),(single,seeds[:1])))
    require(fx["flow"].keys() == fx["shuffled"].keys(), "predictor parity")
    for group, cols in fx.items():
        for key, v in cols.items():
            require(np.array_equal(v[:326*2], gx[group][key][:326*2]), "leakage")
            require(np.array_equal(v[::2], hx[group][key]), "seed isolation")
    votes = (first[1][:,:,3:6] @ BITS).astype(int)
    for k in (100, 161, 425, 439):
        for size in (6,32):
            freq = np.bincount(votes[k-size:k,0], minlength=8)
            observed = [fx["flow"][f"h{size}_{i}"][(k-100)*2] for i in range(8)]
            require(np.array_equal(freq, observed), "histogram alignment")
    toy = {key: ["inner", 0, .1, .9] for key in CONDITIONS}
    toy["flow"] = ["flips", 3, .1, .9]
    rows, _ = simulate(seeds, "p20", "original", nets, toy)
    ref = u.simulate(seeds, "p20", "original", nets)[0]
    for key, expected in ref:
        require(np.allclose(dict(rows)[key], expected, rtol=0, atol=1e-9), "U parity")
    print("PASS five flow signals, matched features, shuffle, causal timing, isolation, U parity")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"models.json").open("x") as f:
        trees = calibrate(nets)
        json.dump(trees, f, separators=(",",":"))
        f.write("\n")
    with (folder/"seeds.csv").open("x", newline="") as a, (folder/"trace.csv").open("x", newline="") as b:
        logs = [csv.writer(f, lineterminator="\n") for f in (a,b)]
        logs[0].writerow([*KEY, "method", *FIELDS])
        logs[1].writerow([*KEY, "window", *STATS])
        for mode, level in CASES:
            for out, rows in zip(logs, simulate(SEEDS, mode, level, nets, trees)):
                for key, values in rows:
                    out.writerow([*key, *values])
            print("evaluate", level, mode, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    require(args.self_test or args.out, "supply --self-test or --out DIRECTORY")
    networks = load()
    self_test(networks)
    if not args.self_test:
        run(args.out, networks)
