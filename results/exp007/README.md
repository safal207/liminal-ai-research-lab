# EXP-007 — Unified Intelligence Field

Executed locally: 64 cells, eight groups, 512 seeds per scenario, six scenarios, 10 methods, 3072 scenario/seed combinations and 30720 method evaluations. Each run estimates 64 hidden scalar targets from noisy observations. Targets are used only for evaluation. Shared seeds pair the protocols within each scenario.

## Findings

- Matched budget: 126 scalar deliveries for star, gossip, tree and hierarchical protocols; group-only uses 112; isolated uses 0. No free broadcast.
- The two-tier field produces exactly the same predictions as central adaptive empirical-Bayes shrinkage. Peak incidence (sends plus receives) falls from 126 to 28 (4.5x less) relative to a star, with four rather than two logical communication phases. Global binary tree uses only six peak incidences but estimates a single common mean.
- Strong groups: MSE 0.1202 vs central mean 3.4999; group-only 0.1226. Weak groups: field 0.0634 vs central mean 0.0714 and group-only 0.1226.
- Shared target: global mean 0.0170 vs field 0.0262. Wrong groups: isolated 0.9980 vs field 3.2022. Individual targets: isolated 0.9964 vs field 7.9318. Outliers: central median 0.0361 vs field 1.4228.
- Paired bootstrap 95% intervals (5000 resamples over seeds; no multiple comparison correction) are in paired.csv. Negative field-minus-baseline MSE indicates lower error.

The field is an implementation of hierarchical aggregation with known topology and observation noise variance. IDs, topology discovery, headers, synchronization, actual latency, failure and energy costs are not measured. The benchmark is not an LLM experiment or proof of a novel field.

Related work: Boyd et al., Randomized Gossip Algorithms, 2006, https://stanford.edu/~boyd/papers/gossip.html ; empirical Bayes shrinkage, https://pmc.ncbi.nlm.nih.gov/articles/PMC2872278/ .

Reproduce: `python experiments/exp007.py` generates summary.csv, paired.csv and all 30720 rows of per_seed.csv. The first two CSVs are archived; full raw data and executed notebook are available in chat. Repository notebook is rerunnable, without cached outputs. Next: EXP-008, source reliability and dependence-aware signal fusion against duplicated evidence and contamination.
