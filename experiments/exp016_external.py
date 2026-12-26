"""External observer: sees only anonymised weight files and test texts, never run labels."""
import sys
from pathlib import Path
import numpy as np
import torch
from exp016 import GPT, Data, C, SCENARIOS

torch.set_num_threads(1)
corpus, emma, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
data = Data(corpus, emma)
tests = {"A": data.tests("natural")["A"], **{f"B_{s}": data.tests(s)["B"] for s in SCENARIOS}}
batches = {}
for name, seq in tests.items():
    seq = torch.from_numpy(seq)
    starts = torch.arange(0, len(seq) - C - 1, C)
    idx = starts[:, None] + torch.arange(C + 1)
    batches[name] = (seq[idx][:, :-1], seq[idx][:, 1:])
scores = {}
model = GPT()
for path in sorted((out / "snapshots").glob("*.pt")):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    for name, (x, y) in batches.items():
        with torch.no_grad():
            p = torch.cat([torch.softmax(model(xb), -1).gather(-1, yb[..., None])[..., 0]
                           for xb, yb in zip(x.split(64), y.split(64))])
        scores[f"{path.stem}|{name}"] = p.flatten().numpy()
np.savez(out / "external.npz", **scores)
print("external observer scored", len(scores), "snapshot/test pairs")
