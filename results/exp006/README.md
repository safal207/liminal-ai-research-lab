# EXP-006 — Cognitive Optics: selective detail acquisition

Executed locally. Two real datasets (scikit-learn Digits and Wine), one synthetic noise control. 12 repeated stratified splits per task, 60/20/20 train/validation/test, 828 evaluation rows and 9072 test draws across splits (real examples recur across splits). Budgets: 10%, 25%, 50%, rounded down to whole examples. Full detail is a simulated acquisition; all predictions are precomputed, actual latency/FLOPs/RAM and sensing cost are not measured. Batch ranking is label-free; the oracle is explicitly label-aware and only an upper bound.

At 25% acquisition: margin policy 97.338% on Digits vs 97.546% full-only, 92.130% cheap-only, 93.519% random. Wine: 95.833% vs 98.611% full, 87.500% cheap and 89.120% random. Mirror features reduced accuracy relative to gain-basic by 0.208 and 0.926 percentage points on the two real tasks respectively. At other budgets the ranking changes. No reliable benefit from detail on noise control. Keep selective detail as candidate, do not promote the current mirror features to core. These are exploratory means, not independent replication or statistical proof.

Related work: active feature acquisition, https://doi.org/10.24963/ijcai.2026/860. No novelty claim for confidence-margin routing.

Reproduce: `python experiments/exp006.py` generates unrounded summary.csv and per_seed.csv. Stored accuracy_matrix.csv is rounded to six decimal places; blanks mean policy not evaluated at that budget. Notebook in repository is rerunnable; executed notebook with plots delivered separately in chat.

Next: EXP-007 shared field vs local messages, equal communication budget, distributed information tasks and adversarial controls.
