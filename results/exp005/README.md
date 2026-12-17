# EXP-005 — Adaptive hierarchical memory

Status: executed locally; synthetic evidence only, not a discovery claim.

160 paired environment/seed combinations, seven methods, 1120 evaluation rows, 4096 test examples per combination (655360 held-out test draws across combinations, sampled with replacement and shared across methods). Half test examples come from contexts absent in training and validation. Validation uses a different set of unseen contexts.

Main finding: on multiscale environments, adaptive-pruned has 0.34456 mean log loss and 26.475 probability slots, vs tuned fixed-depth 0.35207 and 64 slots. Paired bootstrap 95% interval of loss difference [-0.01297, -0.00148]. Compared with flat lookup (0.51732, 256 slots), pruning reduces probability slots about 9.7x. These slots are an architectural proxy, not measured memory bytes; implementation currently uses dense arrays.

Negative controls: shuffled and parity strongly hurt pruning. A validation router selected flat on every run in both controls, recovering the flat baseline, but did not solve parity. On multiscale it achieved 0.33972 with 69.875 slots on average. Router fitting cost is not included in the size metric. It requires labeled validation and multiple candidate models.

Related work: Willems et al. (1995), context-tree weighting, DOI 10.1109/18.382012; CART; Bayesian hierarchical models. Our benchmark uses a simple fixed prefix tree with evidence-based pruning and mixture, not a claim of a novel general-purpose algorithm.

Reproduce: python -m pip install -r requirements.txt; python experiments/exp005.py. Local versions: NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0. The script regenerates full per-seed CSV and summary. Frozen external tasks, measured serialization size/runtime and topology learning are next.
