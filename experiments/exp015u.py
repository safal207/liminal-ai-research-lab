"""EXP-015U. Observer trust learned online after a paired forecast."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import exp015t as t
from exp015t import j, i, s, T, require, first_failure

ARCH = j.ROOT / "results/exp015u"
SEEDS = list(range(235000, 235160))
OBS = ("inner", "external", "boundary")
METHODS = ("global_both", "fast", "half", *OBS, "equal", "pooled", "random", "council")
GROUPS = (*OBS, "consensus")
KEY = ("mode", "level", "seed")
FIELDS = ("full", "repeat_loss", "quiet", "alpha_sum")
STATS = ("steps", "repeat_steps", "cold", "unchanged", "better", "tied", "worse",
         "minority_right", "minority_tied", "minority_weight", "equal", "pooled",
         "random", "council", "repeat_pooled", "repeat_council")
EPS = 1e-12


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (j.ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    return t.load()


def neighbours(x, mask):
    """Leave-one-out medians over visible peers only. Require at least two peers."""
    n = mask.sum(1, keepdims=True)
    order = np.argsort(np.where(mask, x, np.inf), axis=1)
    rank = order.argsort(1)
    values = np.take_along_axis(np.where(mask, x, 0.), order, axis=1)

    def at(k):
        return np.take_along_axis(values, np.clip(k + (rank <= k), 0, 7), axis=1)

    median = .5 * (at((n-2)//2) + at((n-1)//2))
    valid = mask & (n >= 3)
    return np.where(valid, median, 0.), valid


def quality(v, err2, mask):
    # Positive if the current residual is better explained by the fast variance.
    score = np.log(v) + err2/v
    delta = np.clip(score[0]-score[1], -1, 1)
    return np.where(mask, delta, 0.).sum(1) / np.maximum(1, mask.sum(1))


class Trust:
    """One pooled bank, three placebo banks and three indexed by the lone voter."""
    def __init__(self, n):
        self.rows = np.arange(n)[:, None]
        self.bank = np.zeros((n, 7, 3))
        self.seen = np.zeros((n, 7), int)

    def read(self, votes, placebo):
        majority = votes.sum(1) >= 2
        dissent = votes != majority[:, None]
        split = dissent.any(1)
        group = np.where(split, dissent.argmax(1), 3)
        idx = np.stack((np.zeros_like(group), 1+placebo, 4+group%3), 1)
        logits = self.bank[self.rows, idx]
        weights = np.exp(4*logits)
        weights /= weights.sum(2, keepdims=True)
        choices = (weights * votes[:, None, :]).sum(2)
        choices[~split] = majority[~split, None]
        minority = (weights[:, 2] * dissent).sum(1)
        history = self.seen[self.rows, idx][:, 2] > 0
        self.pending = (votes, idx, split)
        return choices, group, minority, history & split

    def learn(self, reward):
        votes, idx, split = self.pending
        rows, cols = self.rows[split], idx[split]
        signed = (2.*votes[split]-1) * reward[split, None]
        self.bank[rows, cols] = .90*self.bank[rows, cols] + .10*signed[:, None, :]
        self.seen[rows, cols] += 1
        self.pending = None


class Council:
    """No clock time, regime, target or switch labels enter the forecast interface."""
    def __init__(self, seeds, nets):
        n = len(seeds)
        self.clock = s.Clock(seeds, nets[0], "cycle", ("both",))
        self.reader = nets[1]
        self.memory = np.ones((2, n, 8))
        self.inner, self.external, self.boundary = np.zeros((3, n))
        self.trust = Trust(n)
        self.pending = None

    def predict(self, x, mask, placebo):
        require(self.pending is None, "forecast needs previous feedback")
        v = .16 + 3.08*i.predict(self.reader, i.logs(self.memory)[..., None])
        weights = mask/(v+.01)
        base, fast = (weights*x).sum(2)/np.maximum(weights.sum(2), 1e-12)
        median, valid = neighbours(x, mask)
        signal = quality(v+.25, (x-median)**2, valid)
        self.boundary = np.where(valid.any(1), .50*self.boundary+.50*signal, self.boundary)
        votes = np.stack([self.inner, self.external, self.boundary], 1) > 0
        learned, group, share, past = self.trust.read(votes, placebo)
        alpha = np.column_stack((np.zeros_like(base), np.ones_like(base), np.full_like(base, .5),
                                 votes, votes.mean(1), learned))
        pred = (1-alpha)*base[:, None] + alpha*fast[:, None]
        self.pending = (x, mask, v, base, fast)
        return pred, alpha, group, share, past

    def learn(self, y):
        require(self.pending is not None, "feedback needs forecast")
        x, mask, v, base, fast = self.pending
        residual = x-y[:, None]
        reward = np.clip(((base-y)**2 - (fast-y)**2)/.25, -1, 1)
        self.trust.learn(reward)
        signal = quality(v, residual**2, mask)
        seen = mask.any(1)
        self.inner = np.where(seen, .75*self.inner+.25*signal, self.inner)
        self.external = np.where(seen, .8*self.external+.2*reward, self.external)
        active = self.clock.update(residual, mask)[0][5]
        rate = np.where(active, .50, .15)
        self.memory[0] = np.where(mask, self.memory[0]+rate*(residual**2-self.memory[0]), self.memory[0])
        self.memory[1] = np.where(mask, self.memory[1]+.5*(residual**2-self.memory[1]), self.memory[1])
        self.pending = None


def replay(seeds, nets, x, mask, y):
    model = Council(seeds, nets)
    rng = np.stack([np.random.default_rng([k, 104]).integers(3, size=len(x)) for k in seeds], 1)
    shape = (len(x), len(seeds))
    pred, alpha = np.empty((2, *shape, len(METHODS)))
    group, share, past = np.empty(shape, int), np.empty(shape), np.empty(shape, bool)
    for k in range(len(x)):
        pred[k], alpha[k], group[k], share[k], past[k] = model.predict(x[k], mask[k], rng[k])
        model.learn(y[k, :, 0])
    require(np.isfinite(pred).all() and (alpha >= -EPS).all() and (alpha <= 1+EPS).all(), "bounds")
    require(np.array_equal(model.trust.seen[:, 0], (group < 3).sum(0)), "split count")
    for pos in (1, 4):
        require(np.array_equal(model.trust.seen[:, 0], model.trust.seen[:, pos:pos+3].sum(1)),
                "matched updates")
    return pred, alpha, group, share, past


def simulate(seeds, mode, level, nets):
    x, mask, y, steps = t.draw(seeds, mode, level)
    pred, alpha, group, share, past = replay(seeds, nets, x, mask, y)
    loss = (pred-y)**2
    measured = np.broadcast_to(np.arange(T)[:, None] >= 100, group.shape)
    repeats = np.zeros_like(group, bool)
    windows = steps[:, 1:, None] + np.arange(16)
    repeats[windows, np.arange(len(seeds))[:, None, None]] = True
    require((repeats.sum(0) == 16*max(0, steps.shape[1]-1)).all(), "repeat steps")
    full = loss[100:].sum(0)
    early = (loss*repeats[..., None]).sum(0)
    quiet = loss[100:400].sum(0) + loss[800:].sum(0)
    mix = alpha[100:].sum(0)
    totals = [((mode, level, seed, method), (full[c,u], early[c,u], quiet[c,u], mix[c,u]))
              for c, seed in enumerate(seeds) for u, method in enumerate(METHODS)]

    # Passive binary observer: first unmet condition for improvement over equal voting.
    split = group < 3
    changed = np.abs(pred[:, :, -1] - pred[:, :, -4]) > EPS
    diff = loss[:, :, -4] - loss[:, :, -1]
    require(not (changed & ~past).any(), "change before split history")
    better = changed & (diff > EPS)
    gates = np.stack((split, past, changed, better)).reshape(4, -1)
    cuts = first_failure(gates).reshape(group.shape)
    require(np.array_equal(cuts == 0, ~split), "consensus")
    require(np.array_equal(cuts == 4, better), "win count")
    minority = 1 - (alpha[:, :, -4] > .5).astype(int)
    d = (loss[:, :, 0]-loss[:, :, 1])*(2*minority-1)
    values = (measured, repeats, cuts == 1, cuts == 2, cuts == 4,
              (cuts == 3) & (diff >= -EPS), (cuts == 3) & (diff < -EPS),
              split & (d > EPS), split & (np.abs(d) <= EPS), share,
              *[loss[:, :, u] for u in (-4, -3, -2, -1)],
              repeats*loss[:, :, -3], repeats*loss[:, :, -1])
    traces = []
    for g, label in enumerate(GROUPS):
        pick = measured & (group == g)
        fields = [(pick*v).sum(0) for v in values]
        for c, seed in enumerate(seeds):
            traces.append(((mode, level, seed, label), tuple(v[c] for v in fields)))
    return totals, traces


def self_test(nets):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(24, 8))
    mask = rng.random(x.shape) > .3
    mask[:3] = np.arange(8) < np.arange(3)[:, None]
    med, valid = neighbours(x, mask)
    for row, col in np.ndindex(mask.shape):
        other = x[row, mask[row] & (np.arange(8) != col)]
        require(valid[row,col] == (mask[row,col] and len(other) >= 2), "peer count")
        if valid[row,col]:
            require(med[row,col] == np.median(other), "peer median")
    # Losing a vote can increase trust in that minority, independently in each bank.
    bank = Trust(2)
    votes = np.array([[True, False, False], [True, True, True]])
    place = np.array([2, 1])
    a, g, w, prev = bank.read(votes, place)
    require(g.tolist() == [0, 3] and not prev.any() and np.allclose(a[0], 1/3), "cold start")
    bank.learn(np.array([1., -1.]))
    b, _, _, prev = bank.read(votes, place)
    require((b[0] > a[0]).all() and prev.tolist() == [True, False], "reward")
    bank.learn(np.zeros(2))
    other = bank.read(votes[:, [1,0,2]], place)[0]
    require(abs(other[0,2]-1/3) <= EPS and not bank.seen[1].any(), "separate histories")
    seeds = [1111, 1112]
    totals, _ = simulate(seeds, "p20", "original", nets)
    ref, events = t.simulate(seeds, "p20", "original", nets)
    for key, scores in totals:
        if key[-1] == "global_both":
            k = (*key[:2], key[-1], key[2])
            old = next(r[4] for r in ref if r[:4] == k)
            early = sum(r[7] for r in events if r[:4] == k and r[4] > 1)
            require(np.allclose(scores[:2], [old, early], atol=1e-10, rtol=0), "T parity")
    x, m, y, _ = t.draw(seeds, "jitter", "weak")
    x, m, y = x[:444], m[:444], y[:444]
    normal = replay(seeds, nets, x, m, y)
    noisy, target = x.copy(), y.copy()
    noisy[~m] = 33.
    noisy[426:] += 3.
    target[425:] -= 7.
    probe = replay(seeds, nets, noisy, m, target)
    single = replay(seeds[:1], nets, x[:, :1], m[:, :1], y[:, :1])
    for a, b, c in zip(normal, probe, single):
        require(np.array_equal(a[:426], b[:426]), "hidden data or future feedback")
        require(np.allclose(a[:, :1], c, atol=1e-12, rtol=0), "seed isolation")
    print("PASS peer medians, trust routing, T parity, hidden inputs, forecast timing and seed isolation")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"seeds.csv").open("x", newline="") as a, (folder/"contexts.csv").open("x", newline="") as b:
        logs = [csv.writer(f, lineterminator="\n") for f in (a, b)]
        logs[0].writerow([*KEY, "method", *FIELDS])
        logs[1].writerow([*KEY, "group", *STATS])
        for level in j.LEVELS:
            for mode in t.MODES:
                for out, rows in zip(logs, simulate(SEEDS, mode, level, nets)):
                    for key, values in rows:
                        out.writerow([*key, *values])
                print(level, mode, flush=True)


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
