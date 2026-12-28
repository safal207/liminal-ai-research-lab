"""Reproduce the EXP-015W calibration decision, all 1170 paired tests and the observer."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from analyze_exp015u import read, write
import exp015w as w
from exp015w import require, EPS

N = len(w.SEEDS)
DRAW = np.random.default_rng(1006).integers(N,size=(4000,N))
RAW = ("calibration.csv","seeds.csv","trace.csv")
FILES = ("OUTPUTS.sha256","calibration.csv","scores.csv","observer.csv","decisions.csv")
SCORES = ("mode","level","window","control","steps","w_mse","control_mse",
          "gain_pct","low_pct","high_pct","wins","ties","losses")
DETAIL = ("mode","level","window","steps",*w.STATS)


def audit_grid(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows)==87, "calibration rows")
    for m in w.GATES:
        group = [r for r in rows if r["method"]==m]
        require(tuple(float(r["parameter"]) for r in group)==w.GRID[m], "grid order")
        for r in group:
            require(np.isfinite([float(r[k]) for k in ("mean_ratio","worst_excess_pct")]).all(),
                    "calibration stats")
            require(int(r["eligible"])==(float(r["worst_excess_pct"])<=w.LIMIT), "eligible")
        winner = min((r for r in group if int(r["eligible"])),
                     key=lambda r:round(float(r["mean_ratio"]),12))
        require([r for r in group if int(r["selected"])]==[winner], "winner")


def audit_trace(rows, obs, field, size):
    require(np.array_equal(obs["seed"],w.SEEDS), "trace alignment")
    require((sum(obs[k] for k in w.CUTS)==size).all(), "binary partition")
    for name in (*w.CUTS,"v_high","w_high"):
        require((obs[name]==np.floor(obs[name])).all(), "integer counts")
    for name in ("high_saved","high_lost"):
        require((obs[name]<=obs[name[5:]]+1e-10).all(), "large weight subset")
    for suffix in ("high","weight"):
        require((obs["w_"+suffix]<=obs["v_"+suffix]+1e-10).all() and
                (obs["v_"+suffix]<=size+1e-10).all(), "gate only reduces exposure")
    for name,method in (("v_loss","flow"),("w_loss","consequence")):
        require(np.allclose(obs[name],rows[field][:,w.METHODS.index(method)],rtol=0,atol=1e-9),
                "trace reconciliation")
    require(np.allclose(obs["v_loss"]-obs["w_loss"],obs["saved"]-obs["lost"],rtol=0,atol=1e-9),
            "gross and net effects")


def decisions(rows):
    primary = {r[3]:r for r in rows if r[:3]==["p20","original","repeat_loss"]}
    require(len(primary)==15, "missing controls")
    core = [r for r in rows if r[:3] in (["stable","original","full"],["p20","original","quiet"])]
    guard = [r for r in rows if r[3]=="global_both" and r[2] in ("full","quiet")]
    first = [r for r in rows if r[3]=="flow" and r[2]=="first"]
    require((len(core),len(guard),len(first))==(30,42,18), "decision windows")
    base, flow = primary["global_both"],primary["flow"]
    balance = (all(r[7]>=-1 for r in core if r[3]=="global_both") and base[7]>=2 and
               base[8]>0 and primary["council"][7]>=0)
    speed = flow[7]>=-1 and flow[8]>-1
    signed = (all(primary[k][7]>=.10 and primary[k][8]>0
                  for k in ("cap","unsigned","random_sign")) and
              all(r[8]>0 for r in core if r[3]=="flow"))
    rivals = all(primary[k][8]>0 for k in ("fast","half",*w.v.u.OBS,"equal","council"))
    breaches = sum(int(r[7] < -1) for r in guard)
    verdict = balance and speed and signed and rivals and breaches==0
    return [int(x) for x in (balance,speed,signed,rivals,breaches,
                             sum(int(r[7] < -1) for r in first),verdict)]


def analyze(src, out):
    w.load()
    audit_grid(src/RAW[0])
    out.mkdir(exist_ok=True,parents=True)
    (out/FILES[0]).write_bytes("".join(hashlib.sha256((src/f).read_bytes()).hexdigest()+"  "+f+"\n"
                                       for f in RAW).encode())
    (out/RAW[0]).write_bytes((src/RAW[0]).read_bytes())
    np.savetxt(out/"indices.csv",DRAW+1,fmt="%d",delimiter=",")
    table = read(src/RAW[1],"method",w.WINDOWS)
    trace = read(src/RAW[2],"window",w.STATS)
    require((len(table),len(trace))==(53760,12480), "raw totals")
    scores, observer = [], []
    for mode,level in w.v.CASES:
        d = table[(table["mode"]==mode)&(table["level"]==level)].reshape(N,-1)
        c = trace[(trace["mode"]==mode)&(trace["level"]==level)]
        require((d["seed"]==np.array(w.SEEDS)[:,None]).all() and
                (d["method"]==w.METHODS).all(), "pairing")
        require((d["quiet"]+d["first"]+d["repeat_loss"]<=d["full"]+1e-9).all(), "disjoint")
        switches = len(w.v.t.switches(0,mode))
        for field,size in zip(w.WINDOWS,(1100,700,16*min(1,switches),16*max(0,switches-1))):
            x = d[field]
            detail = c[c["window"]==field]
            if not size:
                require(not x.any() and not len(detail), "empty window")
                continue
            audit_trace(d,detail,field,size)
            observer.append([mode,level,field,N*size,*[detail[k].sum() for k in w.STATS]])
            sums = x.sum(0)
            require((sums>0).all(), "denominators")
            boot = np.stack([col[DRAW].sum(1) for col in x.T])
            bounds = np.quantile(100*(1-boot[-1]/boot[:-1]),[.025,.975],axis=1)
            for k,control in enumerate(w.METHODS[:-1]):
                delta = (x[:,k]-x[:,-1])/size
                scores.append([mode,level,field,control,N*size,sums[-1]/(N*size),sums[k]/(N*size),
                               100*(1-sums[-1]/sums[k]),*bounds[:,k],(delta>EPS).sum(),
                               (abs(delta)<=EPS).sum(),(delta < -EPS).sum()])
    require((len(scores),len(observer))==(1170,78), "summary sizes")
    write(out/FILES[2],SCORES,scores)
    write(out/FILES[3],DETAIL,observer)
    names = ("balance","speed","signed","rivals","guard_breaches","first_over_one_pct","adopt")
    verdict = decisions(scores)
    write(out/FILES[4],names,[verdict])
    print("PASS 87 calibration rows, 1170 paired contrasts, 78 partitions and net effects")
    print(dict(zip(names,verdict)))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(),w.ARCH.resolve()), "scratch only")
    analyze(args.raw,args.out)
    if args.check:
        for name in FILES:
            require((args.out/name).read_bytes()==(w.ARCH/name).read_bytes().replace(b"\r\n",b"\n"),name)
        print("PASS exact match to the frozen results")
