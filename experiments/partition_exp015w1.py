"""Exploratory accounting only. Partition the recorded V/W gap, never tune a gate."""
import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from analyze_exp015u import write
from audit_exp015w1 import batch
import exp015w1 as r
from exp015w1 import w, require


def partition(out):
    require(not out.exists(), "use a fresh output path")
    with gzip.open(r.ARCH/"manifest.csv.gz","rt") as f:
        hashes = {x["run_id"]:x["sha256"] for x in csv.DictReader(f)}
    with (r.ARCH/"observer.csv").open() as f:
        records = {(x["mode"],x["window"]):x for x in csv.DictReader(f) if x["level"]=="original"}
    assets = r.frozen()
    params,_ = r.sources()
    results = []
    level = "original"
    for mode in ("p20","stable"):
        arrays = batch(mode,level,w.SEEDS,assets,params)
        diff,strict = [],[]
        for i,seed in enumerate(w.SEEDS):
            tag = f"EXP-015W.{mode}.{level}.{seed}"
            data = tuple(x[:,i] for x in arrays)
            raw = r.capture(mode,level,seed,*data)
            require(r.digest(raw)==hashes[tag],"journal differs from registry")
            losses,flags = r.replay(raw,tag,recorded=data)
            diff.append(losses[:,3]-losses[:,2])
            strict.append(flags[:,0])
        delta,veto = np.array(diff).T, np.array(strict).T
        a,b = arrays[2:4]
        classes = {"unchanged":b==a, "veto":veto,
                   "other_zero":(a>0)&(b==0)&~veto, "partial":(0<b)&(b<a)}
        require((np.sum(list(classes.values()),axis=0)==1).all(),"partition")
        require((delta[b==a]==0).all(),"same weights, changed forecasts")
        steps = np.array([w.v.t.switches(s,mode) for s in w.SEEDS])
        for window,mask in w.masks(steps).items():
            if not mask.any():
                continue
            original = records[mode,window]
            def check(value,ref):
                require(abs(value-float(ref))<1e-6,(mode,window,value,ref))
            check(mask.sum(),original["steps"])
            check((veto & mask).sum(),original["veto"])
            check(delta[veto & mask].sum(),float(original["lost"])-float(original["saved"]))
            total = delta[mask].sum()
            check(total,float(original["all_w_loss"])-float(original["all_v_loss"]))
            partials = []
            for label,group in classes.items():
                selected = group & mask
                d = delta[selected]
                lost,saved = np.maximum(d,0).sum(),np.maximum(-d,0).sum()
                partials.append(lost-saved)
                results.append((mode,level,window,label,len(d),int(selected.any(0).sum()),
                                int((d< -w.EPS).sum()),int((abs(d)<=w.EPS).sum()),int((d>w.EPS).sum()),
                                saved,lost,lost-saved,total))
            check(sum(partials),total)
    require(len(results)==24,"row count")
    write(out,("mode","level","window","group","steps","active_seeds","helped","tied","hurt",
               "saved","lost","w_minus_v","window_w_minus_v"),results)
    print("PASS 320 registered journals, 6 windows, 4 non-overlapping groups")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    partition(p.parse_args().out)
