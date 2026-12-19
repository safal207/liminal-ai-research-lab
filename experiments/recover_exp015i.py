"""Recover the two original EXP-015I networks once, with I data only."""
import hashlib
import json
from pathlib import Path
import tempfile

import exp015i as i

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/exp015j/weights.json"


def recover():
    nets = i.train()
    data = json.dumps([[a.tolist() for a in n] for n in nets]) + "\n"
    restored = tuple(tuple(i.np.array(a) for a in n) for n in json.loads(data))
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        i.run(folder, restored)
        for file in ("summary.csv", "activity.csv"):
            if (folder/file).read_text() != (ROOT/"results/exp015i"/file).read_text():
                raise RuntimeError(f"I archive mismatch: {file}")
        digest = hashlib.sha256((folder/"trajectory.csv").read_bytes()).hexdigest()
        if digest != "99d0481ccf5c2614e6eb042f31b37ae2fe7287b7d9478bb34180b1c4142db208":
            raise RuntimeError("I trajectory mismatch")
    if OUT.exists():
        if OUT.read_text() != data:
            raise RuntimeError("weights mismatch")
    else:
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_bytes(data.encode())
    print("I replay matches both CSVs and the trajectory digest. Frozen weights verified.")


if __name__ == "__main__":
    recover()
