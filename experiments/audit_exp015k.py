"""Post-hoc descriptive audit of the original-contrast partial condition in K."""
from pathlib import Path
import csv
import sys
import exp015k as k
from exp015k import j, i, np, require


def audit(replay, output):
    nets = k.load()
    x, mask, y, events, worse = k.draw(k.SEEDS, "partial", "original")
    states = np.stack([j.schedule(s, "partial")[1] for s in k.SEEDS], axis=1)
    better = np.zeros_like(worse)
    better[1:] = states[:-1] & ~states[1:]
    require(np.array_equal(better.sum(2), events.astype(int)), "improved channel")
    scope = k.Scopes(len(k.SEEDS), nets[0])
    memory = np.ones((2, len(k.SEEDS), 8))
    weights = np.zeros((k.T, *memory.shape))
    active = np.zeros_like(mask)
    loss = np.zeros((2, len(k.SEEDS)))
    for t in range(k.T):
        pred = i.forecast(x[t], mask[t], memory, nets[1])
        w = mask[t]/(.17 + 3.08*i.predict(nets[1], i.logs(memory)[..., None]))
        weights[t] = w/np.maximum(w.sum(2, keepdims=True), 1e-12)
        require(np.allclose(pred, (weights[t]*x[t]).sum(2)), "readout")
        if t >= 100:
            loss += (pred-y[t].T)**2
        residual = x[t]-y[t]
        updates = scope.update(residual, mask[t])[0][[0, 4]]
        active[t] = updates[1]
        memory = np.where(mask[t], memory+np.where(updates, .50, .15)*(residual**2-memory), memory)
    with (replay/"trajectory.csv").open() as f:
        ref = {(r["method"], int(r["seed"])): float(r["total"]) for r in csv.DictReader(f)
               if r["mode"] == "partial" and r["level"] == "original"}
    for m, method in enumerate(("memory","multi")):
        require(np.allclose(loss[m], [ref[method,s] for s in k.SEEDS], rtol=0, atol=1e-10), "replay")
    with output.open("w", newline="") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(["direction","events","accelerated_events_0_15","offset_first","offset_last",
                     "observations","memory_mean_weight","multi_mean_weight"])
        for direction, selector in (("worse",worse), ("better",better)):
            t, col, channel = np.where(selector)
            hits = np.logical_or.reduce([active[t+d,col,channel] for d in range(16)]).sum()
            for a,b in [(0,0),(1,4),(5,8),(9,15)]:
                idx = t[:,None]+np.arange(a,b+1)
                seen = mask[idx,col[:,None],channel[:,None]]
                means = [weights[idx,m,col[:,None],channel[:,None]][seen].mean() for m in range(2)]
                wr.writerow([direction,len(t),hits,a,b,seen.sum(),*means])


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
