"""Exploratory breakdown after EXP-015V. Reuse fixed trees without any tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from analyze_exp015u import read, write
from analyze_exp015v import DRAW
import exp015v as v
from exp015v import require

WINDOWS = (("stable","full"), ("p20","repeat_loss"), ("p20","quiet"))
BANDS = ("zero","0_to_0.25","0.25_to_0.50","0.50_to_0.75","0.75_to_1")
PAIRS = (("council","global_both"),("now","global_both"),("counts","global_both"),
         ("flow","global_both"),("counts","now"),("counts","council"))


def breakdown(mode, nets, trees, raw):
    p, w, y, steps = v.trajectory(v.SEEDS, nets, mode, "original")
    pred, alpha = v.predict(p,w,v.SEEDS,trees)[:2]
    base, flow = ((pred[:,:,k]-y[100:,:,0])**2 for k in (0,-1))
    mix = alpha[:,:,-1]
    category = np.searchsorted([0., .25, .50, .75], mix, side="left")
    repeat = np.zeros(mix.shape,bool)
    repeat[steps[:,1:,None]-100+np.arange(16),np.arange(len(v.SEEDS))[:,None,None]] = True
    time = np.arange(100,v.T)[:,None]
    pick = {"repeat_loss": repeat, "full": np.ones_like(repeat),
            "quiet": np.broadcast_to((time<400) | (time>=800), mix.shape)}
    for key, window in WINDOWS:
        if key != mode:
            continue
        take = pick[window]
        for col, method in enumerate(v.METHODS):
            check = ((pred[:,:,col]-y[100:,:,0])**2*take).sum(0)
            require(np.allclose(check,raw[window][:,col],rtol=0,atol=1e-9), "forecast parity")
        denominator = base[take].sum()
        for i, band in enumerate(BANDS):
            select = take & (category == i)
            per_seed = ((flow-base)*select).sum(0)
            bootstrap = 100*per_seed[DRAW].sum(1)/(base*take).sum(0)[DRAW].sum(1)
            yield [mode,window,band,select.sum(),100*select.sum()/take.sum(),
                   base[select].sum(),flow[select].sum(),100*per_seed.sum()/denominator,
                   *np.quantile(bootstrap,[.025,.975])]


def explain(src, out):
    for line in (v.ARCH/"OUTPUTS.sha256").read_text().splitlines():
        digest, name = line.split()
        require(hashlib.sha256((src/name).read_bytes()).hexdigest()==digest,name)
    out.mkdir(exist_ok=True,parents=True)
    table = read(src/"seeds.csv","method",v.FIELDS)
    trees = json.loads((src/"models.json").read_text())
    nets = v.load()
    risk, extra = [], []
    for mode in ("stable","p20"):
        raw = table[(table["level"]=="original") & (table["mode"]==mode)].reshape(len(v.SEEDS),-1)
        require((raw["method"]==v.METHODS).all() and
                (raw["seed"]==np.array(v.SEEDS)[:,None]).all(), "pairing")
        risk.extend(breakdown(mode,nets,trees,raw))
        for key, window in WINDOWS:
            if key != mode:
                continue
            for method, control in PAIRS:
                a,b = (raw[window][:,v.METHODS.index(m)] for m in (method,control))
                gain = 100*(1-a.sum()/b.sum())
                ci = np.quantile(100*(1-a[DRAW].sum(1)/b[DRAW].sum(1)),[.025,.975])
                extra.append([mode,window,method,control,gain,*ci])
                if method=="flow":
                    total = sum(r[7] for r in risk if r[0:2]==[mode,window])
                    require(abs(total+gain)<1e-9,"band reconciliation")
    write(out/"bands.csv",["mode","window","alpha_band","steps","step_pct","base_sse",
                           "flow_sse","excess_pp","low_pp","high_pp"],risk)
    write(out/"contrasts.csv",["mode","window","method","control","gain_pct","low_pct","high_pct"],extra)
    print("PASS two exact replays of archived per-seed losses and 15 reconciled bands")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    require(args.out.resolve() not in (args.raw.resolve(), v.ARCH.resolve()), "scratch only")
    explain(args.raw,args.out)
