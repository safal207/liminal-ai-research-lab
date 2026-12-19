"""EXP-015J: paired, frozen-weight transfer evaluation. No training here."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import exp015i as i
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "results/exp015j"
T = 1200
SEEDS = list(range(103000, 103160))
LEVELS = {"original": (.4, 1.8), "weak": (.65, 1.35), "strong": (.25, 2.4)}
CASES = [(mode, level) for mode in ("periodic", "random", "stable", "drift")
         for level in LEVELS] + [("partial", "original")]
MODELS = ("memory", "pulse6", "pulse4", "ema", "quorum")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def load_weights():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    nets = tuple(tuple(np.array(a) for a in net)
                 for net in json.loads((ARCH/"weights.json").read_text()))
    for net in nets:
        for array in net:
            array.flags.writeable = False
    return nets


def schedule(seed, mode):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 81]))
    events = np.zeros(T, bool)
    if mode == "periodic":
        events[120::120] = True
    if mode in ("random", "partial"):
        t = rng.integers(120, 181)
        while t <= T-16:
            events[t] = True
            t += rng.integers(40, 201)
    # Initially channels 0,2,4,6 have low noise. Partial swaps one of each type.
    high = np.arange(8) % 2 == 1
    flips = np.zeros((T, 8), bool)
    if mode == "partial":
        for t in np.flatnonzero(events):
            pair = [rng.choice(np.flatnonzero(high)), rng.choice(np.flatnonzero(~high))]
            flips[t, pair] = True
            high[pair] = ~high[pair]
    else:
        flips[events] = True
    states = (np.cumsum(flips, axis=0) + np.arange(8)) % 2 == 1
    return events, states


def draw(seeds, mode, level):
    rngs = [np.random.default_rng(np.random.SeedSequence([seed, 80])) for seed in seeds]
    y = np.stack([r.normal(size=(T, 1)) for r in rngs], axis=1)
    z = np.stack([r.normal(size=(T, 8)) for r in rngs], axis=1)
    mask = np.stack([r.random((T, 8)) >= .15 for r in rngs], axis=1)
    events, states = zip(*(schedule(seed, mode) for seed in seeds))
    events = np.stack(events, axis=1)
    lo, hi = LEVELS[level]
    sigma = np.where(np.stack(states, axis=1), hi, lo)
    if mode == "drift":
        phase = np.arange(T)[:, None, None]/70 + np.arange(8)*np.pi
        sigma = lo + (hi-lo)*(1+np.sin(phase))/2
    return y + z*sigma, mask, y, events


def simulate(data, nets):
    x, mask, labels, events = data
    n = mask.shape[1]
    memory = np.ones((3, n, 8))
    gate = i.Membrane(n, nets[0])
    variances = np.ones((2, n, 8))
    trend = np.zeros((n, 8))
    losses = np.zeros((T, len(MODELS), n))
    starts = np.zeros((T, n), bool)
    fast_steps = np.zeros((T, n), int)
    for t in range(T):
        m, values = mask[t], x[t]
        neural = i.forecast(values, m, memory, nets[1])
        w = m/(variances+.01)
        naive = (w*values).sum(2)/np.maximum(w.sum(2), 1e-12)
        pred = np.concatenate((neural, naive))
        # Neither the current label nor an event indicator enters a forecast.
        y = labels[t]
        losses[t] = (pred-y.T)**2
        residual = values-y
        active, starts[t] = gate.update(residual, m)
        fast_steps[t] = active[2]*m.sum(1)
        rate = np.where(active[:3, :, None], .50, .15)
        err = residual**2
        memory = np.where(m, memory+rate*(err-memory), memory)
        ratio = err/(variances[1]+.1)
        trend = np.where(m, .8*trend+.2*np.clip(ratio-1, -1, 3), trend)
        quorum = ((trend > .5) & m).sum(1, keepdims=True) >= 2
        rates = np.stack([np.full_like(err, .15), np.where(quorum, .5, np.where(ratio>9, .02, .15))])
        variances = np.where(m, variances+rates*(err-variances), variances)

    keep = np.arange(T)[:, None] >= 100
    early = np.zeros_like(events)
    hits = np.zeros(n, int)
    delay = np.zeros(n, int)
    for t, j in zip(*np.where(events)):
        early[t:t+16, j] = True
        found = np.flatnonzero(starts[t:t+16, j])
        if len(found):
            hits[j] += 1
            delay[j] += found[0]
    require(np.isfinite(losses).all(), "finite losses")
    require(np.array_equal(early.sum(0), events.sum(0)*16), "event windows")
    require((hits <= events.sum(0)).all(), "hits")
    outside = keep & ~early
    stats = np.stack([events.sum(0), hits, delay, (starts & keep).sum(0),
                      (starts & outside).sum(0), outside.sum(0), fast_steps[100:].sum(0),
                      mask[100:].sum((0, 2))])
    totals = (losses*keep[:, None, :]).sum(0)
    first = (losses*early[:, None, :]).sum(0)
    return totals, first, stats


def self_test(nets):
    for mode in ("stable", "switch"):
        # Check I's memory, pulses and H controls on exactly I's streams.
        seeds = [71, 72, 73]
        expected = i.simulate(mode, seeds, nets)[0]
        x, m, y, _, _ = zip(*i.stream(mode, seeds))
        events = np.zeros((T, len(seeds)), bool)
        if mode == "switch":
            events[120::120] = True
        totals, first, _ = simulate((np.stack(x), np.stack(m), np.stack(y), events), nets)
        for actual, metric in ((totals, 0), (first, 3)):
            require(np.allclose(actual, expected[metric, [5, 6, 7, 0, 1]], atol=1e-10, rtol=0),
                    "I parity " + mode)
    for mode, level in CASES:
        e, s = schedule(93, mode)
        changes = np.count_nonzero(s[1:] != s[:-1], axis=1)
        require(np.array_equal(changes, e[1:]*(2 if mode == "partial" else 8)), "switch size")
        require(np.all(s.sum(1) == 4), "balanced channels")
        if e.any():
            require(min(np.diff(np.flatnonzero(e))) >= 40, "spacing")
    print("PASS: I parity on five methods, balanced channels and event windows")


def run(directory, nets):
    directory.mkdir(exist_ok=True, parents=True)
    boot = np.random.default_rng(993).integers(len(SEEDS), size=(4000, len(SEEDS)))
    with (directory/"summary.csv").open("w", newline="") as f, \
         (directory/"detections.csv").open("w", newline="") as g, \
         (directory/"trajectory.csv").open("w", newline="") as tf:
        out, det, raw = [csv.writer(handle, lineterminator="\n") for handle in (f, g, tf)]
        out.writerow(["mode","level","metric","control","steps","pulse4_mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        stat_names = ["events","hits","delay_sum","starts","outside_starts","outside_steps",
                      "fast_channel_steps","channel_steps"]
        det.writerow(["mode","level",*stat_names])
        raw.writerow(["mode","level","seed",*stat_names,*["all_"+m for m in MODELS],
                      *["early_"+m for m in MODELS]])
        for mode, level in CASES:
            total, early, stats = simulate(draw(SEEDS, mode, level), nets)
            for j, seed in enumerate(SEEDS):
                raw.writerow([mode,level,seed,*stats[:,j],*total[:,j],*early[:,j]])
            det.writerow([mode,level,*stats.sum(1)])
            onset = stats[0].sum()*16
            steps = (T-100)*len(SEEDS)
            subsets = [("all", total, steps)]
            if onset:
                subsets += [("early", early, onset), ("outside", total-early, steps-onset)]
            for metric, sums, size in subsets:
                agg = sums.sum(1)
                resampled = np.stack([r[boot].sum(1) for r in sums])
                for j in (0,1,3,4):
                    ci = np.quantile(100*(1-resampled[2]/resampled[j]), [.025, .975])
                    out.writerow([mode,level,metric,MODELS[j],size,agg[2]/size,agg[j]/size,
                                  100*(1-agg[2]/agg[j]), *ci])
            print(mode, level, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("exp015j-output"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    frozen = load_weights()
    self_test(frozen)
    if not args.self_test:
        run(args.out, frozen)
