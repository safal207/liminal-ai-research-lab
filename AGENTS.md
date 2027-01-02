# Working in LIMINAL AI Research Lab

Read research.json, then results/exp014/README.md. Inspect experiments/train014.py before modifying a mechanism.
Install requirements.txt in an isolated environment. Run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 python audit014.py
```

Audit stored files, paired runs and aggregate scores without retraining. Keep original seeds, controls, protocols and negative results intact.
Write new results separately. Record the commit and compute budget.
Do not mix PR-only experiments or the companion repository into this snapshot.
