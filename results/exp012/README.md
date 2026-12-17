# EXP-012 — LIMINAL CORE 0.2: selective graph contribution

## Design and execution
New scenario-specific random streams; 12 scenarios × 11 methods × 40 paired replicates = 5,280 seed-level results. 32 nodes, 480 time steps, or 7,372,800 scenario-indexed node-time positions (not independent observations). Each adaptive method receives 48 post-prediction verified targets per node (10%). Every graph method still receives 128 scalar observations per step, even with zero contribution. No bandwidth, latency or memory savings demonstrated. See [frozen protocol](PROTOCOL.md) and hashes in [frozen_sha256.txt](frozen_sha256.txt). Protocol and source were hashed before the first full benchmark. No parameter tuning followed that run.

The minimal gate learns a local EMA correction and a graph correction from discounted verified residual statistics. The conservative coefficient subtracts one estimated standard error from the cross-product mean before clipping. Greedy graph-expert choice avoids implicit duplicate-expert prior weights. This heuristic does not provide calibrated confidence. Graph state remains O(N²); verification and provenance metadata are external.

## Primary results (MSE, lower is better)
| Scenario | Raw | CORE 0.1 | Plain blend | CORE 0.2 |
|---|---:|---:|---:|---:|
| Independent | 0.99834 | 1.28318 | 0.97099 | 0.96801 |
| Heterogeneous | 1.00097 | 0.85602 | 0.66307 | 0.71384 |
| Shared → independent | 0.99626 | 0.93113 | 0.80757 | 0.79921 |
| Shared | 0.99818 | 0.34883 | 0.31595 | 0.42059 |
| Persistent | 1.0017 | 0.2648 | 0.3554 | 0.4178 |

- **Independent target success criterion met**: CORE 0.2 reduces MSE by 24.56% vs CORE 0.1 (paired delta -0.31518; 95% bootstrap interval [-0.31931,-0.31089]), 3.04% vs raw observations, 0.31% vs plain blend. It is also 0.29% better than the learned-local baseline; this is a small effect, not a large graph benefit. Zero graph coefficient on 62.75% of node-time positions; mean graph weight 0.0557.
- **Heterogeneous**: MSE -16.61% vs CORE 0.1 (delta CI [-0.14616,-0.13821]); CORE 0.2 is 7.66% worse than plain blend. Mean graph weights 0.5309 for shared nodes and 0.0496 for independent nodes. On independent half, CORE 0.2 MSE 0.97449 vs CORE 0.1 1.31791.
- **Shared → independent**: overall -14.17% vs CORE 0.1 (delta CI [-0.13600,-0.12782]). Post-transition MSE 1.05594 vs CORE 0.1 1.43015 and raw 0.99481; still worse than raw by 6.14%. Gate response lags: mean weight 0.5710 during steps 120–239 and 0.1867 during 360–479.
- **Overconservatism**: the stringent preserve-benefits criterion fails in all eight inherited structured scenarios (stable, recurring, fast, shared, persistent, persistent switching, copied, wrong provenance), where CORE 0.2 is 20.53–87.80% above the best of the static graph variants. Shared MSE 0.42059 vs ordinary graph 0.22395; persistent 0.4178 vs CORE 0.1 0.2648. Plain blend often better. No overall superiority; equal-scenario mean MSE 1.27624 vs 1.27019 for CORE 0.1 (biased scene dominates this absolute average).
- CORE 0.2 wins 2 of 12 scenarios outright (independent, shared → independent). Plain blend wins heterogeneous. These are exploratory synthetic-model findings with per-contrast unadjusted intervals, not a learned language model or a claim of novelty.

## Reproduce / QA
```sh
sha256sum -c results/exp012/frozen_sha256.txt
python experiments/exp012.py --out results/exp012
```
Automated assertions check future observation and feedback isolation, current-label isolation, hidden-label isolation, no-feedback zero gate, unique-lineage equivalence, coefficient bounds/order, peer uniqueness and non-self peer selection, exact verification count, finite losses and expected rows. Full CSVs in the executed notebook archive, with summary and paired contrasts in the repository. Curves regenerate from source.

## Decision
Retain the **local fallback** and measured adaptive gate as candidates, not as the production default. EXP-013: isolate contributions with ablations and test whether a less conservative or change-sensitive mechanism retains structured-signal accuracy while limiting negative transfer, using a distinct frozen test set. Do not select by EXP-012 test scores alone.
