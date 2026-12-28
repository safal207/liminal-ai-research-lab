"""Generate and independently replay all held-out W decision / feedback journals."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from analyze_exp015u import write
import exp015w1 as r
from exp015w1 import w, require

FILES = ("manifest.csv.gz","episodes.csv.gz","observer.csv","summary.csv")


def batch(mode,level,seeds,assets,params):
    nets,trees = assets
    old,alpha,y,steps = w.v.trajectory(seeds,nets,mode,level)
    pred,weights = w.v.predict(old,alpha,seeds,trees)[:2]
    base = {name:pred[:,:,w.v.METHODS.index(name)] for name in w.BASES}
    a = weights[:,:,-1]
    y = y[100:,:,0]
    h = w.trust(seeds,base["global_both"],base["flow"],y)
    output,wt = w.decide(base,a,h,params)
    p = output[:,:,[w.METHODS.index(name) for name in r.NAMES]]
    return alpha[100:,:,3:6],p,a,wt,h["consequence"],y


def case(config, keep=None):
    mode,level = config
    params,archive = r.sources()
    arrays = batch(mode,level,w.SEEDS,r.frozen(),params)
    # The logger receives only read-only projections after the original W run.
    for arr in arrays:
        arr.flags.writeable = False
    manifest,episodes = [],[]
    for c,seed in enumerate(w.SEEDS):
        tag = f"EXP-015W.{mode}.{level}.{seed}"
        args = tuple(x[:,c] for x in arrays)
        raw = r.capture(mode,level,seed,*args)
        if keep:
            r.write_gz(keep/(tag+".jsonl.gz"),raw)
        # Compare all stepwise losses and W forecasts with the unmodified calculation.
        stats,err = r.check_archive(raw,tag,archive,recorded=args)
        manifest.append((tag,len(raw),r.digest(raw),len(stats)*4,err))
        episodes.extend((mode,level,seed,name,*values) for name,values in stats.items())
    print(mode,level,len(manifest),"journals",flush=True)
    return manifest,episodes


def write_results(dest,man,episodes):
    require(len(man)==3360 and len({m[0] for m in man})==3360,"run count")
    require(len(episodes)==12480 and sum(x[3] for x in man)==49920,"window totals")
    head = ("run_id","bytes","sha256","checks","max_sse_delta")
    columns = ("mode","level","seed","window",*r.TERMS)
    for name,fields,rows in ((FILES[0],head,man),(FILES[1],columns,episodes)):
        tmp = dest/name[:-3]
        write(tmp,fields,rows)
        r.write_gz(dest/name,tmp.read_bytes())
        tmp.unlink()
    groups = {}
    for mode,level,seed,window,*vals in episodes:
        groups.setdefault((mode,level,window),[]).append(vals)
    totals = []
    for key,rows in groups.items():
        require(len(rows)==160,"pair count")
        total = np.sum(rows,axis=0)
        data = dict(zip(r.TERMS,total))
        require(data["veto"]==sum(data[f] for f in ("helped","tied","hurt")),"cuts")
        require(data["after_reset"]<=data["veto"]<=data["steps"],"subset")
        require(abs(data["saved"]-data["lost"]-data["v_loss"]+data["w_loss"])<1e-8,"net")
        active = sum(row[1]>0 for row in rows)
        totals.append((*key,active,*total))
    require(len(totals)==78,"condition count")
    write(dest/FILES[2],("mode","level","window","active_seeds",*r.TERMS),totals)
    write(dest/FILES[3],("runs","decisions","events","sse_checks","max_sse_delta","bytes"),
          [(len(man),len(man)*1100,len(man)*2200,sum(x[3] for x in man),
            max(x[4] for x in man),sum(x[1] for x in man))])


def run(dest,workers,retain):
    require(1<=workers<=8,"use 1 to 8 workers")
    dest.mkdir(parents=True,exist_ok=False)
    keep = dest/"logs" if retain else None
    if keep:
        keep.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(partial(case,keep=keep),w.v.CASES))
    write_results(dest,[row for a,_ in results for row in a],[row for _,b in results for row in b])


def export(tag,path):
    _,mode,level,seed = tag.split(".")
    i = w.SEEDS.index(int(seed))
    require((mode,level) in w.v.CASES and tag==f"EXP-015W.{mode}.{level}.{w.SEEDS[i]}","tag")
    params,archive = r.sources()
    arrays = batch(mode,level,w.SEEDS,r.frozen(),params)
    args = tuple(x[:,i] for x in arrays)
    raw = r.capture(mode,level,w.SEEDS[i],*args)
    import gzip
    with gzip.open(r.ARCH/"manifest.csv.gz","rt") as file:
        expected = next(row["sha256"] for row in csv.DictReader(file) if row["run_id"]==tag)
    r.check_archive(raw,tag,archive,expected,recorded=args)
    r.write_gz(path,raw)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--retain-all",action="store_true")
    p.add_argument("--export",metavar="RUN_ID")
    args = p.parse_args()
    require(args.out.resolve()!=r.ARCH.resolve(),"use a new path")
    if args.export:
        export(args.export,args.out)
    else:
        run(args.out,args.workers,args.retain_all)
