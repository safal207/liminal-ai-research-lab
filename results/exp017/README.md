# EXP-017 · Autonomous Memory Context Recognition
## Formal PASS; recognition hypothesis not demonstrated
On eight nonoverlapping holdout text streams with five frozen MiniGPT-01 checkpoints, the selected router+gate met its predeclared primary and average guardrails. However, the low-affinity threshold 0.34 makes it function identically to a simple unkeyed global memory + the same gate on every ABA holdout. **Do not promote the router as a proven context-recognition mechanism.**

| Condition | Metric | Baseline | router+gate | Δ nats |
|---|---|---:|---:|---:|
| ABA | return first 128 vs oracle reset | 2.57631 | 2.45972 | −0.11659 (−4.53%; 7/8 streams) |
| ABA | B first 128 vs oracle reset | 4.13423 | 4.11755 | −0.01668 |
| ABC | novel phase first 128 vs oracle reset | 3.82614 | 3.79442 | −0.03172 |
| AAA | overall vs global carry | 2.31127 | 2.31550 | +0.00423 |
| ABA | overall vs base GPT | 3.12745 | 2.72283 | −0.40461 (−12.94%) |
| ABC | overall vs oracle reset (diagnostic) | 2.97823 | 3.00926 | +0.03104 (+1.04%) |
| ABA | return first 128 vs global+gate | 2.45972 | 2.45972 | 0.00000 |

Every guardrail was defined on the mean. B_early's worst stream was +0.04017 nats (above +0.025); the win was not universal. Four calibrations and eight holdout streams use separate nonoverlapping intervals of one text corpus. Three counterfactual scenarios per stream reuse the underlying text by design. Five checkpoints are model replicates, not 40 independent corpora. All changes are artificial text transformations, with unchanged model weights.

### Mechanism attribution
- All eight holdout ABA and AAA runs created exactly one bank and never switched. There is no evidence of A recognition, reacquisition or context routing.
- ABC: three of eight runs created a second slot; none reused one. First 128 matched global+gate exactly, and across the full novel phase the bank was worse. Overall ABC was +0.00883 nats versus global+gate.
- Simple global carry without gate was marginally better across all overall scenarios (ABA 2.71827, ABC 2.99776, AAA 2.31127); the gate was not shown to add value. The oracle keyed baseline ABA return was 2.42695.
- The calibration was chosen by the prescribed composite metric. The selected threshold was tied with 0.42 on the primary; neither proved switching. No retuning on holdout.

### Reproducibility
- Frozen protocol, source, split manifest, original checkpoint archive SHA, corpus SHA and input partition specification: FROZEN.sha256.
- Source code: exp017.py + model_reader.py. Baselines in results/2026-12-26-liminalgpt/archives/LIMINAL-MiniGPT-01-Baselines.zip of PR 16 (stacked parent). Exact corpus: public-domain Shakespeare in https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt, SHA256 86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed. Fetch and save corpus.txt for full forward rerun.
- All 1,920 metric rows, calibration choice and holdout tables: results/per_seed.csv, calibration.json and summary.json.
- Compact exact replay input files contain token sequences and the same frozen base probabilities, not outcomes tuned to a future phase. They reconstruct all 1,152 raw array payloads, with exact NPZ SHA256 and zero metric difference. Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_replay.py from this directory. The script confirms all 12 causal-prefix perturbation canaries and exact raw hashes. Complete per-step arrays can be regenerated from these compact files, instead of storing duplicate derived arrays in Git. The original arrays were also retained in the separately delivered full archive.
- Limitations: no natural-domain validation, no training or exact wall-time comparison, same corpus and architecture, no neural context-key learning, no evidence of consciousness or general intelligence.

### Next test proposal (not executed)
Introduce a distinct, predeclared recognition criterion: beat unkeyed global+gate on novel-context NLL or recurrence with a minimum effect size, and demonstrate actual bank switch/reuse in held-out streams. Use a stronger multi-domain corpus (several public-domain authors/languages with a compatible vocabulary) and novel corrupted same-key controls. Choose routing via causal predictive evidence (past log likelihood), not similarity threshold alone. Freeze the protocol on fresh calibration, preserve negative outcomes.
