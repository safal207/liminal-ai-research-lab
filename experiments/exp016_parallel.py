"""Parallel observer: checks pairing and matched doses, mixes the external cache, applies frozen criteria."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from exp016 import Data, C, VOCAB, PHASES, SCENARIOS, SEEDS, DOSES, BATCH, STEPS

corpus, emma, out, dest = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
dest.mkdir(exist_ok=True, parents=True)
data = Data(corpus, emma)
blob = json.loads((out / "records.json").read_text())
records = blob["records"]
external = np.load(out / "external.npz")


def cache_terms(seq, positions, table, update):
    """Trigram cache from the continuity pilot: per-position mixing weight and probability of the target."""
    counts, totals = table
    alpha, prob = np.zeros(len(positions)), np.zeros(len(positions))
    for n, i in enumerate(positions):
        prev = seq[i - 2] if i >= 2 else data.newline
        key = prev * VOCAB + seq[i - 1]
        y, total = seq[i], totals[key]
        alpha[n] = 0.6 * total / (total + 8.0)
        prob[n] = (counts[key, y] + 1.0 / VOCAB) / (total + 1.0)
        if update:
            counts[key, y] += 1
            totals[key] += 1
    return alpha, prob


def new_table():
    return np.zeros((VOCAB * VOCAB, VOCAB), np.int32), np.zeros(VOCAB * VOCAB, np.int32)


caches = {}
for scenario in SCENARIOS:
    for seed in SEEDS:
        streams, tests = data.streams(scenario, seed), data.tests(scenario)
        tables = {"A": new_table(), "B": new_table()}
        stream_terms, test_terms = {}, {}
        for phase in PHASES:
            stream_terms[phase] = cache_terms(streams[phase], range(1, STEPS * BATCH * C + 1), tables[phase[0]], True)
            for dom, seq in tests.items():
                pos = [s + j + 1 for s in range(0, len(seq) - C - 1, C) for j in range(C)]
                test_terms[phase, dom] = cache_terms(seq, pos, tables[dom], False)
        caches[scenario, seed] = stream_terms, test_terms


def nll(p, terms=None):
    if terms is not None:
        p = (1 - terms[0]) * p + terms[0] * terms[1]
    return -np.log(np.maximum(p.astype(np.float64), 1e-30))


# ---- pairing checks ----
by = defaultdict(list)
for r in records:
    by[r["scenario"], r["seed"]].append(r)
checks = dict(runs=len(records), clipped=0, max_norm_mismatch=0.0)
for group in by.values():
    assert len({r["init"] for r in group}) == 1 and len({r["stream"] for r in group}) == 1
    frozen = [r for r in group if r["arm"] == "frozen"][0]
    assert frozen["final"] == frozen["init"]
    for r in group:
        checks["clipped"] += sum(e["clipped"] for e in r["events"])
        if r["arm"] == "random":
            a = [q for q in group if q["arm"] == "adaptive" and q["dose"] == r["dose"]][0]
            want, got = np.array(a["removed"]), np.array(r["removed"])
            assert want.shape == got.shape
            checks["max_norm_mismatch"] = max(checks["max_norm_mismatch"], float(np.max(np.abs(got / want - 1))))

# ---- metrics per run ----
rows, curves = [], []
for r in records:
    stream_terms, test_terms = caches[r["scenario"], r["seed"]]
    probs = np.load(out / f"probs-{r['index']:03d}.npz")
    for cache in ("off", "on"):
        preq = {p: nll(probs[p], stream_terms[p] if cache == "on" else None).reshape(STEPS, -1).mean(1) for p in PHASES}
        test = {}
        for p in PHASES:
            for dom in "AB":
                name = "A" if dom == "A" else f"B_{r['scenario']}"
                pred = external[f"{r['snapshots'][p]}|{name}"]
                test[p, dom] = nll(pred, test_terms[p, dom] if cache == "on" else None).mean()
        rows.append(dict(scenario=r["scenario"], seed=r["seed"], arm=r["arm"], dose=r["dose"] or "", draw=r["draw"],
                         cache=cache,
                         E=(preq["B"][:16].mean() + preq["A2"][:16].mean()) / 2,
                         early_B=preq["B"][:16].mean(), early_A2=preq["A2"][:16].mean(),
                         R=test["B", "A"],
                         N=(test["A1", "A"] + test["B", "B"] + test["A2", "A"]) / 3,
                         testA_after_A1=test["A1", "A"], testA_after_B=test["B", "A"],
                         testB_after_B=test["B", "B"], testA_after_A2=test["A2", "A"],
                         preq_all=np.mean([preq[p].mean() for p in PHASES]),
                         median_step_ms=1000 * float(np.median(r["seconds"]))))
        for p in PHASES:
            curves += [dict(scenario=r["scenario"], seed=r["seed"], arm=r["arm"], dose=r["dose"] or "",
                            draw=r["draw"], cache=cache, phase=p, step=s, nll=round(float(v), 6))
                       for s, v in enumerate(preq[p])]


def write(name, items):
    with open(dest / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(items)


write("per_seed.csv", rows)
write("prequential.csv", curves)
write("events.csv", [dict(scenario=r["scenario"], seed=r["seed"], arm=r["arm"], dose=r["dose"], draw=r["draw"], **e)
                     for r in records for e in r["events"]])


def per_seed(scenario, arm, dose, key, cache="off"):
    return np.array([np.mean([x[key] for x in rows if x["scenario"] == scenario and x["seed"] == s
                              and x["arm"] == arm and x["dose"] == dose and x["cache"] == cache]) for s in SEEDS])


decision = {}
for scenario in SCENARIOS:
    res = {}
    for dose in DOSES:
        for other in ("random", "base"):
            for key in "ERN":
                d = 100 * (1 - per_seed(scenario, "adaptive", dose, key)
                           / per_seed(scenario, other, dose if other == "random" else "", key))
                res[f"{dose}|{other}|{key}"] = dict(mean_pct=float(d.mean()), positive=int((d > 0).sum()),
                                                    per_seed=[float(v) for v in d])
    m = {k.split("|", 1)[1]: v for k, v in res.items() if k.startswith("mild|")}
    success = (any(m[f"random|{k}"]["mean_pct"] >= 2 and m[f"random|{k}"]["positive"] == 5 for k in "ER")
               and all(m[f"{o}|{k}"]["mean_pct"] >= -2 for o in ("random", "base") for k in "ERN"))
    failure = (any(m[f"{o}|{k}"]["mean_pct"] <= -2 for o in ("random", "base") for k in "ERN")
               or all(abs(m[f"random|{k}"]["mean_pct"]) < 2 for k in "ER"))
    forgetting = per_seed(scenario, "base", "", "testA_after_B") - per_seed(scenario, "base", "", "testA_after_A1")
    decision[scenario] = dict(verdict="SUCCESS" if success else "FAILURE" if failure else "INCONCLUSIVE",
                              base_forgetting_nats=[float(v) for v in forgetting],
                              R_informative=bool(forgetting.mean() > 0), comparisons=res)
decision["overall"] = "SUCCESS" if all(decision[s]["verdict"] == "SUCCESS" for s in SCENARIOS) else "NOT SUCCESS"
decision["checks"] = checks
decision["emma_sha256"] = blob["emma_sha256"]
(dest / "decision.json").write_text(json.dumps(decision, indent=1) + "\n")

print("overall", decision["overall"], checks)
for s in SCENARIOS:
    print("\n##", s, decision[s]["verdict"], "forgetting(base) nats", np.round(decision[s]["base_forgetting_nats"], 4))
    for cache in ("off", "on"):
        print(f" cache {cache}:  E      R      N    testA(A1) testB   testA(A2) ms/step")
        for arm, dose in [("frozen", ""), ("base", "")] + [(a, d) for d in DOSES for a in ("adaptive", "random")]:
            vals = [per_seed(s, arm, dose, k, cache).mean() for k in
                    ("E", "R", "N", "testA_after_A1", "testB_after_B", "testA_after_A2", "median_step_ms")]
            print(f"  {arm:8s} {dose:6s}", " ".join(f"{v:.4f}" for v in vals))
    for k, v in decision[s]["comparisons"].items():
        print(f"  d {k:16s} {v['mean_pct']:+.3f}%  positive {v['positive']}/5")
    vol = [e["fraction_of_norm"] for r in records if r["scenario"] == s and r["arm"] == "adaptive" and r["dose"] == "mild"
           for e in r["events"]]
    vol2 = [e["fraction_of_norm"] for r in records if r["scenario"] == s and r["arm"] == "adaptive" and r["dose"] == "strong"
            for e in r["events"]]
    print(f"  removed share of tensor norm per event: mild {100 * np.mean(vol):.3f}% strong {100 * np.mean(vol2):.3f}%")
