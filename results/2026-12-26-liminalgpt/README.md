# LIMINALGPT research checkpoint — 2026-12-26

This research archive preserves the original exploratory work on the small MiniGPT model and the subsequent independent audits and stress tests. It does **not** change the default controller, train a new full-scale model, or claim a breakthrough. Both positive and negative results are retained.

## Index and disposition

| Study | Evidence | Disposition |
|---|---|---|
| [Research audit](RESEARCH_AUDIT.md) | Historical EXP-001–015, MiniGPT-01–05, sparse observer pilots, exact PR15 source | Distinguish archived results from new/replayed tests |
| [Original archives](archives/) | Five MiniGPT archives including ten FP32 checkpoints; eight synthetic observer pilots | Reproducible inputs and results, including unsuccessful variants |
| [Continuity](continuity/README.md) | 5×108416-parameter frozen MiniGPT, synthetic micro-pilot; carry NLL −8.1% on known recurrence, stale history can hurt | Conditional benefit of keyed external cache; no model-size claim |
| [Efficiency](efficiency/EFFICIENCY-AUDIT.md) | Pilot 8 replay: 120 rows exactly match non-timing metrics. Block prefix canary: disjoint blocks cut off preceding-block influence (0/7680); adjacent bridge restores influence (7680/7680) | Synthetic retrieval speedup; no end-to-end attention speed/quality claim |
| [Causal switcher](switcher/README.md) | Calibration 32 seeds, held-out 64×21; full −3.304%, repeat −5.384%, worst quiet +0.667% | Screening pass in simulator, no default change; original raw per-seed arrays were not retained, code and aggregate output retained |
| [Feedback stress](stress/README.md) | 64×21 new seed, 30 arms, true per-seed window losses retained; 8/24 nonzero arms pass | Fails below 50% feedback for tested settings; zero exactly base |
| [Aging trust](aging/README.md) | Frozen H64, 32 calibration seeds and 64×21 holdout; 11/12 primary arms pass vs 0/12 unaged; worst quiet +1.239% vs +5.740% | Strict holdout failure; conditional benefit, not default |

## Reproduction

Base simulator revision: `411bb49e75d824675915da659666f8af06644ea1` (PR #15); current archive is stacked on that branch. For stress and aging, the original standalone archive used a separate exact source snapshot, but inside the repository the small loader resolves the root `experiments/` directory and `exp015u.load()` verifies frozen hashes. Computational logic is identical. Python 3.12 and NumPy 2.3.5 used for new controller experiments. See the individual reports for source corpus SHA, seeds, window definitions, comparator budgets, and commands. To run switcher, pass the repository `experiments/` directory. To run MiniGPT continuity and block canary, use the matching checkpoint ZIP under `archives/`.

Run `sha256sum -c SHA256SUMS` from this archive directory to check publication bytes. All binary inputs are experiment artifacts (original weights, generated results, public-domain Shakespeare corpus reference), not personal records. Raw arrays for stress/aging are per-seed window statistics, not individual-timestep predictions. The original MiniGPT archives are preserved unchanged. No paid API or GPU used. No universal robustness, model growth, or actual inference cost savings demonstrated by these gate tests; the base experts still receive full post-prediction targets.
