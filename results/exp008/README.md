# EXP-008 — Resonance Intelligence: evidence provenance

Executed locally: 8 source families, 40 seeds, 6 synthetic scenarios, 6 methods, 1200 labeled training examples and 1500 held-out examples per scenario/seed. 1440 evaluations and 360000 test draws counted across scenario/seed combinations; common random numbers and identical independent test sets mean these are not all independent draws. All methods share the same reports per test. 

## Findings

- Duplicates: family Bayes accuracy 96.65% vs calibrated independent evidence 93.95% (+2.705 pp, paired 95% bootstrap interval [2.510, 2.902] pp); family logistic regression 96.13% (+0.518 pp, interval [0.408, 0.627] pp). High-confidence error (wrong with predicted confidence >=95%, as share of all examples) 0.532% vs 6.053% for calibrated independent evidence. Family logistic has fewer high-confidence errors than family Bayes (0.373%).
- Corrupted source: its original reliability falls from 94% to 5%, while its report count grows from 3 to 33. Family Bayes 62.88% accuracy; fixed cap of 1.5 nats per family improves to 77.865% (+14.985 pp, interval [13.612, 16.468] pp). Unweighted family vote reaches 82.58%, a stronger accuracy baseline. The cap has slightly better log loss than unweighted family vote (0.5105 vs 0.5256).
- Independent matched reports: calibrated independent model wins (98.70% vs family Bayes 98.46%). Incorrect provenance also hurts family Bayes on log loss relative to family logistic. No universal winner.

## Limits

Known group labels, supervised calibration, synthetic binary reports, independent latent families, scenario parameters and cap chosen by experiment author. Wrong-provenance control randomizes lineage. No actual text, source discovery, cross-family shared errors, or LLM evaluation. Bootstrap intervals use 5000 resamples over paired seeds without multiple-comparison adjustment. No novelty claim. Prior work: Dong et al. (2009), Integrating Conflicting Data: The Role of Source Dependence; Dawid and Skene (1979), DOI 10.2307/2346806.

Reproduce: `python experiments/exp008.py` (outputs summary.csv, paired.csv and per_seed.csv alongside the script). The checked-in summary is the measured local result. Full raw results and executed notebook delivered in chat; repository notebook is a rerunnable version without cached outputs. Next: EXP-009, evolutionary selection of evidence-fusion rules with a restricted verification budget and regime shifts.
