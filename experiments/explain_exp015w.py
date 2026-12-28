"""Descriptive timing analysis after EXP-015W, not used to select any parameter."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
from analyze_exp015u import read, write
from analyze_exp015w import DRAW
import exp015w as w
from exp015w import require


def explain(raw, out):
    out.mkdir(exist_ok=True,parents=True)
    for line in (w.ARCH/"OUTPUTS.sha256").read_text().splitlines():
        digest, name = line.split()
        require(hashlib.sha256((raw/name).read_bytes()).hexdigest()==digest, name)
    with (raw/"calibration.csv").open(newline="") as f:
        params = {r["method"]:float(r["parameter"]) for r in csv.DictReader(f) if int(r["selected"])}
    data = read(raw/"seeds.csv","method",w.WINDOWS)
    rows = data[(data["mode"]=="p20")&(data["level"]=="original")].reshape(len(w.SEEDS),-1)
    require((rows["method"]==w.METHODS).all() and
            (rows["seed"]==np.array(w.SEEDS)[:,None]).all(), "pairing")
    pred, a, h, y, windows = w.stream(w.SEEDS,"p20","original",w.load())
    estimates, gated = w.decide(pred,a,h,params)
    loss = (estimates-y[:,:,None])**2
    phases, starts = [], []
    for window in ("first","repeat_loss"):
        same = windows[window]
        require((same==same[:,:1]).all(), "p20 schedule")
        subset = same[:,0]
        per_step = loss[subset].reshape(-1,16,len(w.SEEDS),len(w.METHODS)).sum(0)
        require(np.allclose(per_step.sum(0),rows[window],atol=1e-10,rtol=0), "held-out totals")
        base, flow, cons = (per_step[:,:,w.METHODS.index(k)] for k in ("global_both","flow","consequence"))
        runs = [x[subset].reshape(-1,16,len(w.SEEDS)) for x in (a,gated)]
        denom = flow.sum()
        for k in range(16):
            diff = (cons[k]-flow[k])
            interval = np.quantile(100*diff[DRAW].sum(1)/flow.sum(0)[DRAW].sum(1),[.025,.975])
            n = runs[0].shape[0]*len(w.SEEDS)
            phases.append([window,k,n,base[k].sum()/n,flow[k].sum()/n,cons[k].sum()/n,
                           runs[0][:,k].mean(),runs[1][:,k].mean(),100*diff.sum()/denom,*interval])
        lag = [np.where((r>.75).any(1),(r>.75).argmax(1),16) for r in runs]
        require((lag[0]<=lag[1]).all(), "W cannot promote an earlier strong weight")
        for model,x in zip(("flow","consequence"),lag):
            # A value of 16 means no crossing in the measurement window.
            freq = np.bincount(x.ravel(),minlength=17)
            starts.append([window,model,x.size,np.median(x),x.mean(),*freq])
    write(out/"timing.csv",["window","offset","events","base_mse","v_mse","w_mse","v_share",
                            "w_share","excess_pp","low_pp","high_pp"],phases)
    write(out/"activation.csv",["window","model","events","median_capped","mean_capped",
                                *[f"at_{k}" for k in range(16)],"never_in_16"],starts)
    print("PASS 32 offsets, full reconciliation of all 16 models, no earlier W crossings")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(),w.ARCH.resolve()), "scratch only")
    explain(args.raw,args.out)
