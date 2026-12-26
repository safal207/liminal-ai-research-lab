"""EXP-016 trainer and internal observer. See results/exp016/PROTOCOL.md."""
import argparse, csv, hashlib, io, json, pickle, time, zipfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/2026-12-26-liminalgpt/archives/LIMINAL-MiniGPT-01-Baselines.zip"
CORPUS_SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SEEDS = range(900, 905)
SCENARIOS = ("natural", "conflict")
DOSES = {"mild": 0.10, "strong": 0.30}
LAM, EVERY, BETA, DRAWS = 0.5, 8, 0.9, 3
D, HEADS, C, LAYERS, VOCAB = 64, 4, 64, 2, 66
BATCH, STEPS = 4, 144
PHASES = ("A1", "B", "A2")


# ---------- model: same architecture as MiniGPT-01 baseline.py ----------
class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv, self.out = nn.Linear(D, 3 * D), nn.Linear(D, D)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (a.reshape(b, t, HEADS, d // HEADS).transpose(1, 2) for a in self.qkv(x).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).contiguous().reshape(b, t, d))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.attn, self.ln2 = nn.LayerNorm(D), Attention(), nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.pos = nn.Embedding(VOCAB, D), nn.Embedding(C, D)
        self.blocks = nn.Sequential(*[Block() for _ in range(LAYERS)])
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, VOCAB, bias=False)
        self.head.weight = self.token.weight

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.token(x) + self.pos(torch.arange(x.shape[1])))))


def load_checkpoint(seed):
    with zipfile.ZipFile(ARCHIVE) as z:
        ck = torch.load(io.BytesIO(z.read(f"baseline_{seed}.pt")), map_location="cpu", weights_only=True)
    assert ck["data_sha256"] == CORPUS_SHA
    model = GPT()
    model.load_state_dict(ck["state"])
    return model


def weight_hash(model):
    h = hashlib.sha256()
    for _, p in model.named_parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


# ---------- data ----------
class Data:
    def __init__(self, corpus_path, emma_path):
        raw = Path(corpus_path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == CORPUS_SHA
        with zipfile.ZipFile(ARCHIVE) as z:
            chars = json.loads(z.read("dataset.json"))["chars"]
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.newline = self.stoi["\n"]
        self.text = raw.decode()
        cal = self.text[892315:1003854]
        third = len(cal) // 3
        self.a1, self.a2, self.a_test = (self.encode(cal[i * third:(i + 1) * third if i < 2 else None]) for i in range(3))
        emma_raw = Path(emma_path).read_bytes()
        self.emma_sha = hashlib.sha256(emma_raw).hexdigest()
        self.emma = "".join(c for c in emma_raw.decode("latin-1") if c in self.stoi)
        self.length = STEPS * BATCH * C + 1
        assert len(self.a1) >= self.length and len(self.a2) >= self.length and len(self.emma) >= 6 * self.length
        lower = "abcdefghijklmnopqrstuvwxyz"
        perm = np.random.default_rng(16016).permutation(26)
        self.cipher = str.maketrans(lower, "".join(lower[i] for i in perm))

    def encode(self, s):
        return np.array([self.stoi.get(c, VOCAB - 1) for c in s], dtype=np.int64)

    def b_segment(self, scenario, index):
        s = self.emma[index * self.length:(index + 1) * self.length]
        return self.encode(s.translate(self.cipher) if scenario == "conflict" else s)

    def streams(self, scenario, seed):
        cut = self.length
        return {"A1": self.a1[:cut], "B": self.b_segment(scenario, seed - 900), "A2": self.a2[:cut]}

    def tests(self, scenario):
        return {"A": self.a_test, "B": self.b_segment(scenario, 5)}


# ---------- internal observer: reads copies, never writes to the model ----------
class InternalObserver:
    def __init__(self):
        self.events, self.previous = [], {}

    def see(self, step, phase, name, index, before, after, clipped):
        mask = np.sort(index.numpy().copy())
        old = self.previous.get(name)
        removed = float((before - after).double().norm())
        self.events.append(dict(step=step, phase=phase, tensor=name, k=len(mask), removed=removed, clipped=clipped,
                                overlap=None if old is None else len(np.intersect1d(mask, old)) / len(mask)))
        self.previous[name] = mask


def forget(params, scores, frac, arm, schedule, event, generator, observer, step, phase):
    """Weaken weights in place. Returns removed L2 norm per tensor."""
    removed = []
    for t, (name, p) in enumerate(params):
        w = p.data.view(-1)
        k = int(frac * w.numel())
        norm_all = float(w.double().norm())
        clipped = False
        if arm == "adaptive":
            index = torch.topk(scores[t].view(-1), k, largest=False).indices
            lam = LAM
        else:
            index = torch.randperm(w.numel(), generator=generator)[:k]
            lam = schedule[event][t] / float(w[index].double().norm())
            clipped = lam > 1
            lam = min(lam, 1.0)
        before = w[index].clone()
        w[index] = before * (1 - lam)
        removed.append(float((before - w[index]).double().norm()))
        if observer is not None:
            observer.see(step, phase, name, index, before, w[index], clipped)
            observer.events[-1]["fraction_of_norm"] = removed[-1] / norm_all
    return removed


def run(data, scenario, seed, arm, dose=None, draw=0, schedule=None, observe=True, snapshots=None):
    """One sequential A1 -> B -> A2 pass. Predict first, then update."""
    model = load_checkpoint(seed)
    params = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks") and p.ndim == 2]
    assert len(params) == 8
    learns = arm != "frozen"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=0.0)
    scores = [torch.zeros_like(p) for _, p in params] if arm == "adaptive" else None
    generator = torch.Generator().manual_seed(160000 + seed * 10 + draw)
    observer = InternalObserver() if observe and arm in ("adaptive", "random") else None
    streams = data.streams(scenario, seed)
    record = dict(scenario=scenario, seed=seed, arm=arm, dose=dose, draw=draw, init=weight_hash(model),
                  stream=hashlib.sha256(b"".join(streams[p].tobytes() for p in PHASES)).hexdigest(),
                  snapshots={}, seconds=[])
    probs, removed_log, step, event = {}, [], 0, 0
    for phase in PHASES:
        seq = torch.from_numpy(streams[phase])
        target_probs = np.empty(STEPS * BATCH * C, dtype=np.float32)
        for s in range(STEPS):
            starts = s * BATCH * C + torch.arange(BATCH) * C
            x = torch.stack([seq[i:i + C] for i in starts])
            y = torch.stack([seq[i + 1:i + C + 1] for i in starts])
            tic = time.perf_counter()
            with torch.set_grad_enabled(learns):
                logp = F.log_softmax(model(x), -1).gather(-1, y[..., None])[..., 0]
            target_probs[s * BATCH * C:(s + 1) * BATCH * C] = logp.detach().exp().flatten().numpy()
            if learns:
                opt.zero_grad(set_to_none=True)
                (-logp.mean()).backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scores is not None:
                    with torch.no_grad():
                        for score, (_, p) in zip(scores, params):
                            score.mul_(BETA).add_((p * p.grad).abs(), alpha=1 - BETA)
                opt.step()
                step += 1
                if arm in ("adaptive", "random") and step % EVERY == 0:
                    with torch.no_grad():
                        removed_log.append(forget(params, scores, DOSES[dose], arm, schedule, event,
                                                  generator, observer, step, phase))
                    event += 1
            record["seconds"].append(time.perf_counter() - tic)
        probs[phase] = target_probs
        if snapshots is not None:
            blind = hashlib.sha256(f"016|{scenario}|{seed}|{arm}|{dose}|{draw}|{phase}".encode()).hexdigest()[:24]
            torch.save(model.state_dict(), Path(snapshots) / f"{blind}.pt")
            record["snapshots"][phase] = blind
    record.update(final=weight_hash(model), removed=removed_log,
                  events=observer.events if observer else [])
    return record, probs


def preflight(data):
    """Each checkpoint must reproduce its archived test NLL before the experiment starts."""
    test = torch.from_numpy(data.encode(data.text[int(len(data.text) * .9):]))
    starts = torch.randint(0, len(test) - C - 1, (512,), generator=torch.Generator().manual_seed(8100))
    with zipfile.ZipFile(ARCHIVE) as z:
        rows = csv.DictReader(z.read("baseline_metrics.csv").decode().splitlines())
        expected = {int(r["seed"]): float(r["test_nll"]) for r in rows}
    idx = starts[:, None] + torch.arange(C + 1)
    out = {}
    for seed in SEEDS:
        model = load_checkpoint(seed)
        with torch.no_grad():
            logits = model(test[idx][:, :-1])
            nll = float(F.cross_entropy(logits.flatten(0, 1), test[idx][:, 1:].flatten()))
        assert abs(nll - expected[seed]) < 1e-5, (seed, nll, expected[seed])
        out[seed] = [nll, expected[seed]]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus")
    ap.add_argument("emma")
    ap.add_argument("out", help="new directory for raw outputs")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(args.out)
    (out / "snapshots").mkdir(parents=True)
    data = Data(args.corpus, args.emma)
    (out / "preflight.json").write_text(json.dumps(preflight(data)))
    records = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            def go(arm, **kw):
                record, probs = run(data, scenario, seed, arm, snapshots=out / "snapshots", **kw)
                np.savez(out / f"probs-{len(records):03d}.npz", **probs)
                record["index"] = len(records)
                records.append(record)
                return record
            go("frozen")
            go("base")
            for dose in DOSES:
                adaptive = go("adaptive", dose=dose)
                for draw in range(DRAWS):
                    go("random", dose=dose, draw=draw, schedule=adaptive["removed"])
            # non-intervention check for the internal observer
            silent, _ = run(data, scenario, seed, "adaptive", dose="mild", observe=False)
            watched = [r for r in records if r["scenario"] == scenario and r["seed"] == seed
                       and r["arm"] == "adaptive" and r["dose"] == "mild"][0]
            assert silent["final"] == watched["final"]
            print(scenario, seed, "done", flush=True)
    (out / "records.json").write_text(json.dumps(dict(records=records, emma_sha256=data.emma_sha)))
