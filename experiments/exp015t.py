"""EXP-015T. Frozen global controllers under periodic and irregular switches."""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import exp015s as s
from exp015r import i, j, T, require
from observe_exp015s import first_failure, others

ARCH = j.ROOT / "results/exp015t"
SEEDS = list(range(223000, 223160))
MODES = ("p20", "p25", "p40", "p50", "p100", "jitter", "stable")
METHODS = ("memory", "global_old", "global_both")
GAPS = np.arange(20, 61, 5)
KEY = ("mode", "level", "method", "seed")
TOTALS = ("loss", "early", "starts", "pre", "post")
COUNTS = ("hit", "new", "wrong", "lag", "detector", "memory", "admission", "local", "timer")
EVENT = ("ordinal", "step", "gap", "early", *COUNTS)


def load():
    for line in (ARCH / "FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (j.ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    return s.load()


def switches(seed, mode):
    if mode == "stable":
        return np.empty(0, int)
    if mode == "jitter":
        gaps = np.random.default_rng([seed, 103]).permutation(GAPS)
        return 400 + np.cumsum(np.r_[0, gaps])
    require(mode in MODES, "mode")
    return np.arange(400, 800, int(mode[1:]))


def draw(seeds, mode, level):
    x, mask, y, ev = j.draw(seeds, "stable", level)
    steps = np.stack([switches(k, mode) for k in seeds])
    require(np.all(np.diff(steps, axis=1) >= 16) and steps.shape[1] % 2 == 0,
            "non-overlap and return")
    ev[steps, np.arange(len(seeds))[:, None]] = True
    initial = np.arange(8) % 2 == 1
    state = initial ^ (ev.cumsum(0) % 2 == 1)[..., None]
    require((state[800:] == initial).all(), "quiet return")
    low, high = j.LEVELS[level]
    z = (x - y) / np.where(initial, high, low)
    return y + z * np.where(state, high, low), mask, y, steps


def ready_from_samples(t, residual, visible, slow, peers):
    """Read-only reconstruction of global gate, independent of the window buffer."""
    err, mask = residual[t], visible[t]
    n = np.maximum(1, mask.sum(1))
    sign = np.abs((np.sign(err) * mask).sum(1)) / n
    size = (np.abs(err) * mask / np.sqrt(slow + .1)).sum(1) / n
    allowed = mask & (err**2 <= .64) & ~((sign >= .75) & (size >= 2))[:, None]
    votes = peers.sum(1, keepdims=True) - peers
    passed = np.zeros_like(allowed)
    for width, minimum, rule in ((2, 2, votes >= 3), (4, 3, votes == 2), (8, 6, votes == 1)):
        start = t + 1 - width
        recent, prior = slice(start, t+1), slice(start-24, start)
        nr, no = visible[recent].sum(0), visible[prior].sum(0)
        er = (visible[recent] * residual[recent]**2).sum(0)
        eo = (visible[prior] * residual[prior]**2).sum(0)
        passed |= rule & (nr >= minimum) & (no >= 16) & (er <= .20*nr) & (eo >= 1.5*no)
    return allowed & passed


class Observer:
    """Track nested prerequisites. No switch labels enter the forecast or the clock."""
    def __init__(self, n):
        self.pair, self.cert = np.zeros((2, 11, 2*n, 8), bool)
        self.trace = np.zeros((T, 2, n, 4, 8), bool)

    def record(self, t, before, clock, residual, visible, launched):
        prev, reliable, slow, timer = before
        pair = prev & clock.control.previous
        self.pair[t % 11] = pair
        self.cert[t % 11] = pair & reliable
        if not 400 <= t < 800:
            return
        raw = others(self.pair.any(0))
        certified = others(self.cert.any(0))
        peers = clock.ttl[0] > 0
        admitted = others(peers)
        ready = ready_from_samples(t, residual, visible, slow, peers)
        require(not (admitted & ~certified).any() and not (ready & ~admitted).any(), "nested")
        require(np.array_equal(ready & (timer == 0), launched), "observer vs global launch")
        self.trace[t] = np.stack((raw, certified, admitted, ready), 1).reshape(self.trace[t].shape)


def simulate(seeds, mode, level, nets):
    n = len(seeds)
    x, mask, y, steps = draw(seeds, mode, level)
    residual = np.tile(x-y, (1, 2, 1))
    visible = np.tile(mask, (1, 2, 1))
    clock = s.Clock(seeds, nets[0], "cycle", ("old", "both"))
    observer = Observer(n)
    memory = np.ones((3, n, 8))
    fast, start = np.zeros((2, T, 3, n, 8), bool)
    loss = np.zeros((T, 3, n))
    for t in range(T):
        pred = i.forecast(x[t], mask[t], memory, nets[1])
        loss[t] = (pred - y[t].T)**2
        # The global arm uses slot 5 in outputs and slot 3 among the seven timers.
        snapshot = (clock.control.previous.copy(), clock.was_reliable.copy(),
                    clock.control.slow.copy(), clock.timer[3].copy())
        active, launched, _ = clock.update(residual[t], visible[t])
        fast[t, 1:] = active[5].reshape(2, n, 8)
        start[t, 1:] = launched[5].reshape(2, n, 8)
        observer.record(t, snapshot, clock, residual, visible, launched[5])
        rate = np.where(fast[t], .50, .15)
        memory = np.where(mask[t], memory + rate*((x[t]-y[t])**2-memory), memory)
    require(np.isfinite(loss).all() and not (fast & ~mask[:, None]).any(), "observability")
    require(not (start & ~fast).any(), "launch without fast update")
    totals, events = [], []
    for col, seed in enumerate(seeds):
        times = steps[col]
        windows = times[:, None] + np.arange(16)
        for u, method in enumerate(METHODS):
            key = (mode, level, method, seed)
            early = loss[windows, u, col].sum(1)
            launches = start[:, u, col].any(1)
            totals.append((*key, loss[100:, u, col].sum(), early.sum(), launches[100:].sum(),
                           launches[100:400].sum(), launches[800:].sum()))
            if u == 0 or not len(times):
                continue
            # Odd-numbered channels improve on the first switch, even on the next.
            improved = np.arange(8) % 2 != (np.arange(len(times)) % 2)[:, None]
            accelerated = fast[windows, u, col]
            reached = accelerated.any(1)
            new = start[windows, u, col].any(1)
            raw, cert, admit, ready = observer.trace[windows, u-1, col].any(1).transpose(1, 0, 2)
            tests = np.stack([raw, cert, ready, new])[:, improved]
            stops = first_failure(tests).reshape(len(times), 4)
            require(np.array_equal((stops == 4).sum(1), (new & improved).sum(1)), "starts")
            lag = np.where(reached, accelerated.argmax(1), 16)
            for k, t in enumerate(times):
                good = improved[k]
                cuts = (stops[k] == 2)
                passed = admit[k, good]
                events.append((*key, k+1, t, t-times[k-1] if k else 0, early[k],
                               reached[k, good].sum(), new[k, good].sum(), reached[k, ~good].sum(),
                               lag[k, good].sum(), (stops[k] == 0).sum(), (stops[k] == 1).sum(),
                               (cuts & ~passed).sum(), (cuts & passed).sum(), (stops[k] == 3).sum()))
    return totals, events


def self_test(nets):
    seeds = [1011, 1012]
    for mode in MODES:
        times = switches(seeds[0], mode)
        if mode == "jitter":
            require(np.array_equal(np.sort(np.diff(times)), GAPS) and times[-1] == 760, "jitter")
        if len(times):
            require(times[0] == 400 and times[-1]+16 <= 800, "windows")
    sample = draw(seeds, "p40", "original")
    ref = s.r.draw(seeds, "cycle", "original")
    for a, b in zip(sample[:3], ref[:3]):
        require(np.array_equal(a, b), "S observations")
    totals, events = simulate(seeds, "p40", "original", nets)
    original, _ = s.simulate(seeds, "cycle", "original", nets)
    for row in totals:
        _, _, method, seed, *values = row
        u, col = s.methods("cycle").index(method), seeds.index(seed)
        expected = [original[k][u, col] for k in ("loss", "early", "starts", "pre_starts", "post_starts")]
        require(np.allclose(values, expected, rtol=0, atol=1e-10), "S totals")
        if method != "memory":
            group = [r for r in events if r[:4] == row[:4]]
            for k, field in enumerate(("hits", None, "wrong", "lag_sum")):
                if field:
                    require(sum(r[8+k] for r in group) == original[field][u, col], "S event counts")
    many = simulate(seeds, "jitter", "weak", nets)
    one = simulate(seeds[:1], "jitter", "weak", nets)
    for a, b in zip(many, one):
        subset = [r[4:] for r in a if r[3] == seeds[0]]
        require(np.allclose(subset, [r[4:] for r in b], rtol=0, atol=1e-10), "seed isolation")
    require(np.array_equal(first_failure(np.arange(4)[:, None] < np.arange(5)), np.arange(5)),
            "binary boundaries")
    print("PASS S parity, jitter schedule, seed isolation, independent observer, binary boundaries")


def run(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder/"seeds.csv").open("x", newline="") as a, (folder/"events.csv").open("x", newline="") as b:
        seed, event = [csv.writer(f, lineterminator="\n") for f in (a, b)]
        seed.writerow([*KEY, *TOTALS])
        event.writerow([*KEY, *EVENT])
        for level in j.LEVELS:
            for mode in MODES:
                totals, events = simulate(SEEDS, mode, level, nets)
                seed.writerows(totals)
                event.writerows(events)
                print(level, mode, len(events), flush=True)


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
