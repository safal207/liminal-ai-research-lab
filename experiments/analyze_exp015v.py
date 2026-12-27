"""Recompute the paired comparisons and check every binary observer partition."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_exp015u import read, write
import exp015v as v
from exp015v import require

N = len(v.SEEDS)
DRAW = np.random.default_rng(1005).integers(N, size=(4000, N))
FILES = ("OUTPUTS.sha256", "scores.csv", "observer.csv", "models.json")
HEADER = ("mode", "level", "window", "control", "steps", "flow_mse", "control_mse",
          "gain_pct", "low_pct", "high_pct", "wins", "ties", "losses")
DETAIL = ("mode", "level", "window", "steps", *v.CUTS, "flow_loss", "scrambled_loss",
          "flow_share", "recent_share", "council_share")


def decisions(rows):
    primary = {r[3]: r for r in rows if r[:3] == ["p20","original","repeat_loss"]}
    require(len(primary) == len(v.METHODS)-1, "primary controls")
    signal = [k for k in ("counts","recent","shuffled")
              if primary[k][7] < .1 or primary[k][8] <= 0]
    safety = [r[:3] for r in rows if r[3] == "global_both" and r[2] != "repeat_loss" and r[7] < -1]
    core = [k for k in safety if k in (["stable","original","full"], ["p20","original","quiet"])]
    base = primary["global_both"]
    balance = not core and base[7] >= 2 and base[8] > 0 and primary["council"][7] >= 0
    rivals = [k for k in ("fast","half",*v.u.OBS,"equal","council") if primary[k][8] <= 0]
    print("Order", not signal, "misses", signal)
    print("Balance", balance, "critical guard misses", core)
    print("Other controls with nonpositive lower bound", rivals)
    print("Guard breaches", len(safety), safety)
    print("Adopt", balance and not (signal or safety or rivals))


def audit(data, trace, field, size):
    require(np.array_equal(trace["seed"], v.SEEDS), "trace pairs")
    require((sum(trace[k] for k in v.CUTS) == size).all(), "binary partitions")
    for stat in (*v.CUTS,):
        require((np.floor(trace[stat]) == trace[stat]).all(), "integer counts")
    for m in ("flow","scrambled"):
        require(np.allclose(trace[m+"_loss"], data[field][:,v.METHODS.index(m)],
                            atol=1e-10, rtol=0), "per-seed loss reconciliation")
    for m in ("flow","recent","council"):
        mix = trace[m+"_alpha"]
        require((mix <= size + 1e-10).all(), "share bounds")
        if field == "full":
            require(np.allclose(mix, data["alpha_sum"][:,v.METHODS.index(m)],
                                atol=1e-10, rtol=0), "full alpha")


def analyze(src, out):
    v.load()
    out.mkdir(parents=True, exist_ok=True)
    raw = ("models.json", "seeds.csv", "trace.csv")
    digests = [hashlib.sha256((src/name).read_bytes()).hexdigest()+"  "+name+"\n" for name in raw]
    (out/FILES[0]).write_bytes("".join(digests).encode())
    require(tuple(json.loads((src/raw[0]).read_text())) == v.CONDITIONS, "calibration names")
    (out/raw[0]).write_bytes((src/raw[0]).read_bytes())
    np.savetxt(out/"indices.csv", DRAW+1, fmt="%d", delimiter=",")
    table = read(src/raw[1], "method", v.FIELDS)
    trace = read(src/raw[2], "window", v.STATS)
    require(len(table)==53760 and len(trace)==9600, "row counts")
    scores, observer = [], []
    for mode, level in v.CASES:
        d = table[(table["level"] == level) & (table["mode"] == mode)].reshape(N, -1)
        c = trace[(trace["level"] == level) & (trace["mode"] == mode)]
        require((d["seed"] == np.array(v.SEEDS)[:,None]).all() and
                (d["method"] == v.METHODS).all(), "raw pairing")
        require((d["quiet"]+d["repeat_loss"] <= d["full"] + 1e-10).all(), "subsets")
        require((d["alpha_sum"] <= 1100 + 1e-10).all(), "alpha")
        length = 16*max(0, len(v.t.switches(0,mode))-1)
        for field,size in (("full",1100),("repeat_loss",length),("quiet",700)):
            x = d[field]
            detail = c[c["window"] == field]
            if not size:
                require(len(detail)==0 and not x.any(), "empty windows")
                continue
            audit(d, detail, field, size)
            observer.append([mode,level,field,size*N,*[detail[k].sum() for k in v.STATS[:-3]],
                             *[detail[k].mean()/size for k in v.STATS[-3:]]])
            total = x.sum(0)
            require((total > 0).all(), "denominators")
            boot = np.stack([col[DRAW].sum(1) for col in x.T])
            bounds = np.quantile(100*(1-boot[-1]/boot[:-1]), [.025,.975], axis=1)
            for k, control in enumerate(v.METHODS[:-1]):
                delta = (x[:,k]-x[:,-1])/size
                scores.append([mode,level,field,control,size*N,total[-1]/(size*N),total[k]/(size*N),
                               100*(1-total[-1]/total[k]), *bounds[:,k], (delta>v.EPS).sum(),
                               (abs(delta)<=v.EPS).sum(), (delta < -v.EPS).sum()])
    require((len(scores),len(observer)) == (900,60), "output counts")
    write(out/FILES[1],HEADER,scores)
    write(out/FILES[2],DETAIL,observer)
    print("PASS 900 paired comparisons, 60 partitions, per-seed errors and mixing weights")
    decisions(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(), v.ARCH.resolve()), "scratch only")
    analyze(args.raw, args.out)
    if args.check:
        for name in FILES:
            require((args.out/name).read_bytes() == (v.ARCH/name).read_bytes().replace(b"\r\n", b"\n"),
                    name)
        print("PASS archived checksums, models and tables")
