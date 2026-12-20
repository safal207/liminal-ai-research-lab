"""EXP-015K: response scope. The detector and reader are frozen in J."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015j as j
from exp015j import i, np, require, T

ARCH = j.ROOT / "results/exp015k"
SEEDS = list(range(115000, 115160))
CASES = [(mode, level) for mode in ("partial", "random", "stable", "drift")
         for level in j.LEVELS] + [("block", "original"), ("split", "original")]
METHODS = ("memory", "pulse4", "local", "group", "multi", "broadcast")
COUNTERS = ("events", "any_hits", "target_hits", "targets", "covered",
            "starts", "outside_starts", "outside_steps", "fast_updates", "observations")


def draw(seeds, mode, level):
    # Use J's actual streams, including its initial parity assignment.
    source = "random" if mode in ("block", "split") else mode
    x, mask, y, events = j.draw(seeds, source, level)
    schedule = np.stack([j.schedule(s, source)[1] for s in seeds], axis=1)
    if mode in ("block", "split"):
        # Invert J's simulator to recover the same noise draws, outside the learner.
        noise = (x-y)/np.where(schedule, 1.8, .4)
        for col, seed in enumerate(seeds):
            rng = np.random.default_rng([seed, 82])
            flags = np.arange(8) % 2 == 1
            for t in np.flatnonzero(events[:, col]):
                if mode == "block":
                    start = 4*rng.integers(2)
                    flags[start:start+4] ^= True
                else:
                    for start in (0, 4):
                        block = flags[start:start+4]
                        pair = [rng.choice(np.flatnonzero(block)), rng.choice(np.flatnonzero(~block))]
                        block[pair] ^= True
                schedule[t:, col] = flags
        x = y + noise*np.where(schedule, 1.8, .4)
    worse = np.zeros_like(schedule)
    worse[1:] = schedule[1:] & ~schedule[:-1]
    expected = {"partial": 1, "random": 4, "block": 2, "split": 2}.get(mode, 0)
    require(np.array_equal(worse.sum(2), expected*events), "wrong switch count")
    if mode in ("block", "split"):
        require(np.all(worse[events, :4].sum(1) % 2 == int(mode == "split")), "block layout")
    return x, mask, y, events, worse


class Scopes:
    """The three component clocks are independent. Multi takes their union."""
    def __init__(self, n, detector):
        self.gate = i.Membrane(n, detector)
        self.timers = [np.zeros((n, k), int) for k in (8, 2, 1)]

    def route(self, witness, allowed):
        n = len(witness)
        group = witness.reshape(n, 2, 4).sum(2) >= 2
        global_vote = witness.sum(1, keepdims=True) >= 3
        starts, masks = [], []
        for timer, trigger in zip(self.timers, (witness, group, global_vote)):
            start = trigger & (timer == 0)
            timer[start] = 18
            starts.append(start.any(1))
            masks.append(np.repeat(timer > 14, 8//timer.shape[1], axis=1) & allowed)
            np.maximum(timer-1, 0, out=timer)
        return starts, masks

    def update(self, residual, m):
        before = self.gate.previous
        scale = np.sqrt(self.gate.slow+.1)
        active, fire = self.gate.update(residual, m)
        denom = np.maximum(m.sum(1), 1)
        sign = np.abs((np.sign(residual)*m).sum(1))/denom
        amplitude = (np.abs(residual)*m/scale).sum(1)/denom
        allowed = m & ~((sign >= .75) & (amplitude >= 2))[:, None]
        starts, masks = self.route(before & self.gate.previous, allowed)
        local, group, full = masks
        multi = local | group | full
        broadcast = multi.any(1, keepdims=True) & m
        any_start = np.logical_or.reduce(starts)
        launched = np.stack((np.zeros_like(fire), fire, starts[0], starts[1], any_start, any_start))
        return np.stack((np.zeros_like(m), active[2, :, None] & m, local, group, multi, broadcast)), launched


def simulate(data, nets):
    x, mask, labels, events, worse = data
    n, k = len(mask[0]), len(METHODS)
    scope = Scopes(n, nets[0])
    memory = np.ones((k, n, 8))
    losses = np.zeros((T, k, n))
    starts = np.zeros((T, k, n), bool)
    updates = np.zeros((T, k, n, 8), bool)
    for t in range(T):
        pred = i.forecast(x[t], mask[t], memory, nets[1])
        losses[t] = (pred-labels[t].T)**2
        residual = x[t]-labels[t]
        updates[t], starts[t] = scope.update(residual, mask[t])
        rate = np.where(updates[t], .50, .15)
        memory = np.where(mask[t], memory+rate*(residual**2-memory), memory)

    # Event timing and direction are used only for scoring.
    require(np.isfinite(losses).all(), "non-finite scores")
    require(not (updates & ~mask[:, None]).any(), "masked update")
    require(np.array_equal(updates[:, 4].any(2), updates[:, 5].any(2)), "timing")
    require(np.array_equal(starts[:, 4], starts[:, 5]), "launches")
    windows = np.zeros_like(events)
    hits = np.zeros((k, n), int)
    any_target, covered = hits.copy(), hits.copy()
    for t, col in zip(*np.where(events)):
        windows[t:t+16, col] = True
        hits[:, col] += starts[t:t+16, :, col].any(0)
        reached = updates[t:t+16, :, col].any(0) & worse[t, col]
        covered[:, col] += reached.sum(1)
        any_target[:, col] += reached.any(1)
    require(np.array_equal(windows.sum(0), events.sum(0)*16), "overlapping windows")
    outside = ~windows & (np.arange(T)[:, None] >= 100)
    total = losses[100:].sum(0)
    early = (losses*windows[:, None, :]).sum(0)
    stats = np.stack(np.broadcast_arrays(
        events.sum(0), hits, any_target, worse.sum((0, 2)), covered,
        starts[100:].sum(0), (starts*outside[:, None, :]).sum(0), outside.sum(0),
        updates[100:].sum((0, 3)), mask[100:].sum((0, 2))))
    return total, early, stats


def self_test(nets):
    for mode in ("random", "partial", "stable", "drift", "block", "split"):
        data = draw([111, 112], mode, "original")
        a, b, counters = simulate(data, nets)
        old_a, old_b, old_stats = j.simulate(data[:4], nets)
        for actual, ref in ((a, old_a), (b, old_b)):
            require(np.allclose(actual[:2], ref[[0, 2]], atol=1e-10, rtol=0), "J errors")
        require(np.array_equal(counters[[0,1,5,6,7,8,9], 1], old_stats[[0,1,3,4,5,6,7]]),
                "J detection parity")
    witness = np.zeros((4, 8), bool)
    witness[0, 0] = witness[1, :2] = witness[2, [0, 4]] = witness[3, :3] = True
    router = Scopes(4, nets[0])
    for step in range(19):
        _, arms = router.route(witness, np.ones_like(witness))
        actual = np.logical_or.reduce(arms).sum(1).tolist()
        require(actual == ([1, 4, 2, 8] if step < 4 or step == 18 else [0]*4), "scope clock")
    print("PASS: J parity, channel masks, layouts, pulse clocks and matched broadcast")


PAIRS = [("multi", b) for b in METHODS if b != "multi"] + [
    (a, b) for a in ("local", "group") for b in ("memory", "pulse4")] + [("pulse4","memory")]


def evaluate(folder, nets):
    folder.mkdir(exist_ok=True, parents=True)
    draws = np.random.default_rng(994).integers(len(SEEDS), size=(4000, len(SEEDS)))
    with (folder/"summary.csv").open("w", newline="") as f, \
         (folder/"activity.csv").open("w", newline="") as g, \
         (folder/"trajectory.csv").open("w", newline="") as tf:
        out, act, raw = [csv.writer(handle, lineterminator="\n") for handle in (f, g, tf)]
        out.writerow(["mode","level","metric","method","control","steps","mse","control_mse",
                      "gain_pct","low_pct","high_pct"])
        act.writerow(["mode","level","method",*COUNTERS])
        raw.writerow(["mode","level","method","seed","total","early",*COUNTERS])
        for mode, level in CASES:
            total, early, stats = simulate(draw(SEEDS, mode, level), nets)
            for k, method in enumerate(METHODS):
                act.writerow([mode,level,method,*stats[:,k].sum(1)])
                for z, seed in enumerate(SEEDS):
                    raw.writerow([mode,level,method,seed,total[k,z],early[k,z],*stats[:,k,z]])
            count = stats[0,0].sum()*16
            steps = (T-100)*len(SEEDS)
            subsets = [("all", total, steps)]
            if count:
                subsets += [("early", early, count), ("outside", total-early, steps-count)]
            for metric, sums, size in subsets:
                agg = sums.sum(1)
                boot = np.stack([r[draws].sum(1) for r in sums])
                for a, b in PAIRS:
                    u, v = METHODS.index(a), METHODS.index(b)
                    ci = np.quantile(100*(1-boot[u]/boot[v]), [.025, .975])
                    out.writerow([mode,level,metric,a,b,size,agg[u]/size,agg[v]/size,
                                  100*(1-agg[u]/agg[v]), *ci])
            print(mode, level, flush=True)


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (j.ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    return j.load_weights()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("exp015k-output"))
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    frozen = load()
    self_test(frozen)
    if not args.self_test:
        evaluate(args.out, frozen)
