# EXP-010 — Self-organizing intelligence

Executed locally: 32 cells, 40 paired seeds, 480 time steps, 6 synthetic scenarios, 10 methods, 2400 evaluation rows. 3,686,400 cell/time observations across scenario/seed combinations, with shared random numbers across scenarios and methods. Every non-isolated sparse method receives four scalar peer observations per node per step (128 deliveries); dense learning receives 992, including prediction inputs. Oracle group membership is privileged; not a deployable method.

Sparse discounted weighted topology uses three historically similar peers and one exploration peer. It learns squared pair differences only from acquired observations after predicting and uses past distance to downweight dissimilar peers. No latent targets or group labels enter this learner. Fixed author-selected parameters: prior distance 8, EMA rate 0.15, observation-noise variance 1. Dense comparator has the same EMA rate per observed pair, not a fully tuned competitor.

## Results
- Recurring topology: MSE 0.35689 vs random-weighted 1.03533 at equal budget (65.5% lower); paired difference -0.67844, 95% bootstrap interval [-0.68355,-0.67369]. Frozen learned graph 2.34808. Dense weighted 0.31865 at 7.75x more scalar deliveries.
- Fast topology: 0.53590 vs random-weighted 1.12377 and dense weighted 0.60640. Difference vs dense -0.07049, interval [-0.07741,-0.06398]. Do not generalize this result outside these hyperparameters and generators.
- Stable: 0.27371 vs dense 0.24901. Individual targets: isolated 0.99876 vs sparse 1.23270. Biased sensors: clean-cell MSE 0.27862 vs isolated 0.99793, but all-cell MSE 7.99664 vs isolated 8.99170; bias persists at the faulty sensors.
- Same-group peer share on recurring scenario: 0.74787 vs random-weighted 0.22585. This is diagnostic only, evaluated using hidden groups.

Limitations: dense arrays are retained and scanned, actual RAM/latency/bytes/energy not measured; no request overhead, independent external tasks, language models, or graph-learning SOTA comparisons. Bootstrap intervals over 40 seeds, exploratory without multiplicity adjustment. Checks include future-observation isolation, unique peers and no self-links at initial step, row and scalar-delivery accounting. No novelty claim. Related work: Kalofolias 2016, https://proceedings.mlr.press/v51/kalofolias16.html ; Online Graph Learning under Smoothness Priors, https://arxiv.org/abs/2103.03762.

Reproduce: `python experiments/exp010.py` generates CSVs alongside the script. Archived all per-seed rows, summaries and paired comparisons. Full time curves regenerate from code and are delivered separately in chat. Repository notebook is rerunnable without cached outputs. Next: integrated LIMINAL CORE 0.1 with frozen tests, equal budgets and ablations.
