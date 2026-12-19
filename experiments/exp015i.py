"""EXP-015I. Run with Python 3.12 and NumPy 2.3.5 beside exp015h.py."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
from pathlib import Path
import numpy as np
import exp015h as h

MODES = ("memory", "pulse6", "pulse4", "budget")
NAMES = h.METHODS + MODES
SEEDS = list(range(91000, 91160))
CAPACITY = 4.0


def stream(s, seeds, steps=1200):
    # Same draw order as frozen H. Only the simulator and training use sigma.
    rngs = [np.random.default_rng(np.random.SeedSequence([seed, h.SCENARIOS.index(s)]))
            for seed in seeds]
    labels = np.stack([r.normal(size=steps) for r in rngs], axis=1)
    z = np.stack([r.normal(size=(steps, 8)) for r in rngs], axis=1)
    seen = np.stack([r.random((steps, 8)) >= (.65 if s == "gaps" else .15)
                     for r in rngs], axis=1)
    spike = np.zeros_like(z)
    if s == "isolated":
        spike = np.stack([8*r.normal(size=(steps, 8))*(r.random((steps, 8)) < .03)
                          for r in rngs], axis=1)
    if s == "correlated":
        for j, r in enumerate(rngs):
            event = r.random(steps) < .05
            chosen = np.argsort(r.random((steps, 8)), axis=1) < 6
            spike[:, j] = 8*r.normal(size=(steps, 1))*event[:, None]*chosen
    for t in range(steps):
        phase = 0 if s == "stable" else t//120 % 2
        sigma = np.where(np.arange(8) % 2 == phase, .4, 1.8)
        if s == "drift":
            sigma = .4 + 1.4*(1+np.sin(t/70 + np.arange(8)*np.pi))/2
        y = labels[t, :, None]
        yield y + z[t]*sigma + spike[t], seen[t], y, sigma, spike[t]


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -35, 35)))


def predict(net, x):
    w, b, v, c = net
    return sigmoid((np.tanh(x @ w + b)*v).sum(axis=-1) + c[0])


def fit(x, y, seed, balance=False):
    """One hidden layer, eight tanh units. SGD with fixed-size batches."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, .35, (x.shape[1], 8))
    b, v, c = np.zeros(8), rng.normal(0, .35, 8), np.zeros(1)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for step in range(1800):
        if balance:
            idx = np.r_[rng.choice(pos, 128), rng.choice(neg, 128)]
        else:
            idx = rng.integers(len(y), size=256)
        a = x[idx]
        hidden = np.tanh(a @ w + b)
        grad = (sigmoid(hidden @ v + c[0]) - y[idx])/len(idx)
        dh = (1-hidden**2)*grad[:, None]*v
        rate = .12 if step < 1400 else .04
        w -= rate*(a.T @ dh)
        b -= rate*dh.sum(axis=0)
        v -= rate*(hidden.T @ grad)
        c -= rate*grad.sum()
    return w, b, v, c


def logs(a):
    return np.clip(np.log(a + .03), -4, 5)


def features(err, fast, slow):
    return np.stack((logs(err), logs(fast), logs(slow), logs(fast)-logs(slow)), axis=-1)


def train():
    rows = []
    rng = np.random.default_rng(411)
    for s in h.SCENARIOS:
        fast = np.ones((32, 8))
        slow = fast.copy()
        mem = fast.copy()
        for t, (x, m, y, sigma, _) in enumerate(stream(s, range(81000, 81032))):
            err = (x-y)**2
            fast = np.where(m, .5*fast+.5*err, fast)
            if t >= 100:
                # The only oracle labels occur here, in the training split.
                up = s not in ("stable", "drift") and t >= 120 and t % 120 < 6
                target = np.broadcast_to((sigma**2-.16)/3.08, m.shape)
                change = np.broadcast_to(up & (sigma > 1), m.shape)
                use = m & (rng.random(m.shape) < .2)
                rows.append(np.column_stack((features(err, fast, slow)[use],
                                             logs(mem)[use], target[use], change[use])))
            slow = np.where(m, .97*slow+.03*err, slow)
            mem = np.where(m, .85*mem+.15*err, mem)
    data = np.concatenate(rows)
    return fit(data[:, :4], data[:, 6], 412, True), fit(data[:, 4:5], data[:, 5], 413)


class Membrane:
    def __init__(self, n, detector):
        self.detector = detector
        self.fast = np.ones((n, 8))
        self.slow = self.fast.copy()
        self.previous = np.zeros((n, 8), bool)
        self.timer = np.zeros(n, int)
        self.reserve = np.full(n, CAPACITY)

    def update(self, residual, m):
        err = residual**2
        self.fast = np.where(m, .5*self.fast+.5*err, self.fast)
        score = predict(self.detector, features(err, self.fast, self.slow))
        count = np.maximum(m.sum(1), 1)
        sign = np.abs((np.sign(residual)*m).sum(1))/count
        size = (np.abs(residual)*m/np.sqrt(self.slow+.1)).sum(1)/count
        veto = (sign >= .75) & (size >= 2)
        votes = (score >= .80) & m & ~veto[:, None]
        fire = ((votes & self.previous).sum(1) >= 2) & (self.timer == 0)
        self.timer[fire] = 18
        eligible = ~veto & m.any(1)
        pulse = (self.timer > 12) & eligible
        short = (self.timer > 14) & eligible
        paid = pulse & (self.reserve >= 1)
        self.reserve = np.minimum(CAPACITY, self.reserve - paid.astype(float) + .02*(~pulse))
        self.timer = np.maximum(0, self.timer-1)
        self.previous = votes
        self.slow = np.where(m, .97*self.slow+.03*err, self.slow)
        return np.stack((np.zeros_like(pulse), pulse, short, paid)), fire


def forecast(x, m, memory, reader):
    variance = .16 + 3.08*predict(reader, logs(memory)[..., None])
    w = m/(variance+.01)
    return (w*x).sum(2)/np.maximum(w.sum(2), 1e-12)


def simulate(s, seeds, nets, steps=1200):
    base, counts, gates, observed = h.simulate(s, seeds, steps)
    detector, reader = nets
    n = len(seeds)
    gate = Membrane(n, detector)
    memory = np.ones((4, n, 8))
    totals = np.zeros((5, 4, n))
    measured = np.zeros_like(counts)
    accelerated = np.zeros((4, n), int)
    starts = np.zeros(n, int)
    denominator = np.zeros(n, int)
    ema = np.ones((n, 8))
    parity = np.zeros(n)
    for t, (x, m, y, _, spike) in enumerate(stream(s, seeds, steps)):
        pred = forecast(x, m, memory, reader)
        w = m/(ema+.01)
        control = (w*x).sum(1)/np.maximum(w.sum(1), 1e-12)
        # Feedback arrives after all forecasts. No time, scenario or labels to forecast.
        residual = x-y
        loss = (pred-y.T)**2
        active, fire = gate.update(residual, m)
        if t >= 100:
            onset = s not in ("stable", "drift") and t >= 120 and t % 120 < 16
            select = np.stack((np.ones(n, bool), m.any(1), ~m.any(1), np.full(n, onset),
                               ((spike != 0) & m).any(1)))
            totals += select[:, None, :]*loss
            measured += select
            accelerated += active*m.sum(1)
            starts += fire
            denominator += m.sum(1)
            parity += (control-y[:, 0])**2
        rate = np.where(active[:, :, None], .50, .15)
        memory = np.where(m, memory+rate*(residual**2-memory), memory)
        ema = np.where(m, ema+.15*(residual**2-ema), ema)
        assert np.all((gate.reserve >= 0) & (gate.reserve <= CAPACITY))
    sums = np.concatenate((base, totals), axis=1)
    assert np.array_equal(measured, counts)
    assert np.allclose(parity, base[0, 0], atol=1e-11, rtol=0)
    assert np.isfinite(sums).all() and np.all(sums >= 0)
    assert np.all(sums[2] == sums[2, 0])
    assert np.allclose(sums[0], sums[1]+sums[2])
    assert denominator.sum() == observed.sum()
    assert np.all(accelerated[3] <= accelerated[1])
    return sums, counts, accelerated, starts, denominator, gates[2].sum()


def test(nets):
    for s in h.SCENARIOS:
        a = simulate(s, [71, 72], nets, 245)
        b = simulate(s, [71, 72], nets, 245)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    # Deterministic artificial votes test timing, depletion, recovery and veto.
    always = (np.zeros((4, 8)), np.zeros(8), np.zeros(8), np.array([10.]))
    g = Membrane(1, always)
    m = np.ones((1, 8), bool)
    err = np.array([[1., -1.]*4])
    trace = np.stack([g.update(err, m)[0][:, 0] for _ in range(19)])
    assert trace.sum(0).tolist() == [0, 6, 4, 4]
    for _ in range(201):
        assert not g.update(err, ~m)[0].any()
    assert g.reserve[0] == CAPACITY
    for _ in range(3):
        assert not g.update(np.full_like(err, 100.), m)[0].any()
    print("PASS: H parity, masks, determinism, timing, budget, recovery, veto")


def run(directory, nets):
    directory.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(992).integers(len(SEEDS), size=(4000, len(SEEDS)))
    pairs = [("budget", b) for b in NAMES if b != "budget"]
    pairs += [(a, b) for a in ("memory", "pulse6", "pulse4")
              for b in ("local", "fixed_quorum", "memory") if a != b]
    with (directory/"summary.csv").open("w", newline="") as f, \
         (directory/"activity.csv").open("w", newline="") as g, \
         (directory/"trajectory.csv").open("w", newline="") as t:
        wr, gw, tr = [csv.writer(handle, lineterminator="\n") for handle in (f, g, t)]
        wr.writerow(["scenario", "metric", "method", "baseline", "steps", "mse",
                     "baseline_mse", "gain_pct", "low_pct", "high_pct"])
        gw.writerow(["scenario", "starts", "observed_channel_steps", "guarded_field",
                     "pulse6", "pulse4", "budget"])
        tr.writerow(["scenario", "metric", "seed", "steps", *NAMES])
        for s in h.SCENARIOS:
            sums, counts, active, starts, denom, guarded = simulate(s, SEEDS, nets)
            gw.writerow([s, starts.sum(), denom.sum(), guarded, *active.sum(1)[1:]])
            for k, metric in enumerate(h.METRICS):
                d = counts[k].sum()
                if not d:
                    continue
                for j, seed in enumerate(SEEDS):
                    tr.writerow([s, metric, seed, counts[k, j], *sums[k, :, j]])
                if metric not in ("all", "switch16") and not (
                        (s == "gaps" and metric in ("observed", "unobserved")) or
                        metric == "contaminated"):
                    continue
                agg = sums[k].sum(1)
                boot = np.stack([row[draws].sum(1) for row in sums[k]])
                for a, b in pairs:
                    i, j = NAMES.index(a), NAMES.index(b)
                    valid = boot[j] > 0
                    ci = np.quantile(100*(1-boot[i, valid]/boot[j, valid]), [.025, .975])
                    wr.writerow([s, metric, a, b, d, agg[i]/d, agg[j]/d,
                                 100*(1-agg[i]/agg[j]), *ci])
            print(s, "done", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("exp015i-output"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    models = train()
    test(models)
    if not args.self_test:
        run(args.out, models)
