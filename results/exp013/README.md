# EXP-013 — binary group search / CORE 0.3 candidate

## Search
The [frozen protocol](PROTOCOL.md) compares both halves at three binary decisions, follows one feasible branch, then locks the best feasible tested configuration before holdout. Each ablation starts from full CORE 0.2. Eight switchable mechanisms; six group-removal evaluations plus full reference, not eight sequential singleton tests. Five static controls also measured. 12 development + 24 disjoint holdout replicates per scenario; 12 scenarios × 12 evaluated configurations/controls × 36 replicates = **5,184 seed-level results** (1,728 development, 3,456 holdout). 32 nodes, 480 time steps, same 10% verified feedback (48 labels/node). Graph delivers 128 scalar observations per step; no actual bandwidth savings claimed.

The all-on implementation matched the supplied executed EXP-012 notebook exactly on a separate 96-step, 2-seed recurring-input regression check (max absolute prediction and gate difference 0). Automated leakage and gate tests passed. A first development run failed only at JSON serialization of a NumPy boolean; documented [amendment](AMENDMENT.md), no holdout generated before correction. The path was identical after correction. Recorded [initial hashes](initial_sha256.txt) and [final hashes](frozen_sha256.txt).

## Locked path
| Depth | Left removal | Right removal | Chosen |
|---|---|---|---|
| 1 | A: local EMA, topology ranking, lineage, graph EMA (score .73919, feasible) | B: routing, margin, warmup, discount (.56742, fails post-shift constraint) | A |
| 2 | A1: local EMA, topology ranking (.74218) | A2: lineage, graph EMA (.64313) | A2 |
| 3 | A21: lineage (.65582) | A22: graph EMA (.63362) | A22 |

Full score .64641 on development. Winner is A22 (remove only the two smoothed graph forecast candidates; keep local EMA). The binary path and all development metrics were serialized before generating holdout samples: [locked decision](exp013_locked_path.json).

## New-seed holdout results
Equal-scenario average MSE normalized by scenario raw MSE: full **0.644199** vs A22 **0.630531** (relative **-2.1218%**). A22 reduced MSE in all 12 scenarios compared with full; all 12 per-contrast unadjusted paired percentile bootstrap intervals for delta MSE lie below zero. This is a result on unseen synthetic replicates, not an external benchmark.

| Scenario | Full CORE 0.2 | A22 | Relative MSE change |
|---|---:|---:|---:|
| Stable | 0.4676 | 0.4511 | -3.51% |
| Recurring | 0.5300 | 0.5143 | -2.97% |
| Fast | 0.6322 | 0.6188 | -2.12% |
| Shared | 0.4212 | 0.4085 | -3.01% |
| Individual | 0.9690 | 0.9680 | -0.10% |
| Biased | 8.5061 | 8.4095 | -1.14% |
| Persistent | 0.4120 | 0.3883 | -5.77% |
| Persistent switch | 0.4628 | 0.4385 | -5.24% |
| Copied | 0.6331 | 0.6187 | -2.27% |
| Wrong provenance | 0.7492 | 0.7342 | -2.00% |
| Heterogeneous | 0.7096 | 0.7023 | -1.03% |
| Shared→individual | 0.7965 | 0.7871 | -1.18% |

Holdout confirms the locked constraints: individual MSE 97.03% of raw baseline; post-transition MSE 100.53% of full (allowed <=105%). Nevertheless post-transition MSE is 6.28% higher than raw, and A22 still exceeds the best static graph variant by 18.33–81.66% in all eight inherited structured scenarios. B has better average normalized score (.56504) but post-transition MSE is +22.32% vs full (fails threshold), both development and holdout. Do not select B on average alone.

## Interpretation and limitations
- Graph EMA candidate removal is beneficial **conditional on the existing expert-routing and gate pipeline**, not evidence that EMA or temporal memory in general is harmful. The comparison keeps local EMA enabled. Graph EMA outputs can be skipped in a subsequent implementation, but this evaluation generated a shared expert bank and did not measure compute savings.
- Lineage removal alone hurts copied-noise conditions (A21 MSE .7484 vs full .6331); binary split isolated a meaningful difference. The regulation half was not recursively explored: this is constrained binary group search, not an exhaustive factorial or monotonic binary search. Cross-branch interactions may hide other contributors. No guarantee of global optimum or new architecture.
- All scenarios are synthetic numerical estimation, not natural-language tasks, LLM or general intelligence evaluation. CIs are unadjusted, multiple comparisons and scenario design are exploratory.

## Reproduce
```sh
sha256sum -c results/exp013/frozen_sha256.txt
python experiments/exp013.py --out results/exp013
```
Read the summary, paired contrasts and locked path. Full seed-level CSVs and executed notebook are included in the archive. Next: use A22 as a candidate, not an unconditional replacement; continue independent model comparison (EXP-014) and separately investigate the unexpanded regulation half if warranted.
