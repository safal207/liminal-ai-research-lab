"""Rebuild EXP-015S tables and decision from paired raw replay CSVs."""
import argparse
import csv
import hashlib
from pathlib import Path
import exp015s as lab
from exp015s import np, require

PAIRS = [("adaptive_both","adaptive_old"),("global_both","global_old"),
         ("adaptive_both","global_old"),("adaptive_both","memory"),("global_both","memory")]
CUTS = [("adaptive_both","adaptive_old"),("adaptive_both","adaptive_score"),
        ("adaptive_both","adaptive_prior"),("global_both","global_old")]
DRAWS = np.random.default_rng(1002).integers(160,size=(4000,160))


def read(folder,name):
    with (folder/name).open(newline="") as f:
        return list(csv.DictReader(f))


def write(folder,name,header,rows):
    with (folder/name).open("w",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def vector(group,fields):
    result = {k:np.array([float(r[k]) for r in group]) for k in fields}
    require([int(r["seed"]) for r in group]==lab.SEEDS,"missing or reordered seeds")
    require(all((np.isfinite(v)&(v>=0)).all() for v in result.values()),"invalid observations")
    return result


def estimate(a,b,share=False):
    if share:
        delta = 100*(a-b)/4
        value,samples = delta.mean(),delta[DRAWS].mean(1)
    else:
        value = 100*(1-a.sum()/b.sum())
        samples = 100*(1-a[DRAWS].sum(1)/b[DRAWS].sum(1))
    return [float(value),*map(float,np.quantile(samples,[.025,.975]))]


def aggregate(src,out):
    lab.load()
    out.mkdir(exist_ok=True,parents=True)
    names = ("events.csv","observer.csv","seeds.csv")
    digests = "".join(hashlib.sha256((src/n).read_bytes()).hexdigest()+"  "+n+"\n" for n in names)
    (out/"OUTPUTS.sha256").write_bytes(digests.encode())
    np.savetxt(out/"indices.csv",DRAWS+1,fmt="%d",delimiter=",")
    g = {(m,l,u):[] for m,l in lab.CASES for u in lab.methods(m)}
    for row in read(src,"seeds.csv"):
        g[row["mode"],row["level"],row["method"]].append(row)
    data = {k:vector(v,lab.FIELDS) for k,v in g.items()}
    e = {(l,t,u):[] for l in lab.r.j.LEVELS for t in range(400,800,40)
         for u in lab.methods("cycle")}
    for row in read(src,"events.csv"):
        e[row["level"],int(row["step"]),row["method"]].append(row)
    switches = {k:vector(v,lab.EVENT_FIELDS) for k,v in e.items()}
    activity,timeline,coverage,summary = [],[],[],[]
    for (mode,level,u),v in data.items():
        ref = data[mode,level,"memory"]
        for k in ("targets","events"):
            require(np.array_equal(v[k],ref[k]),"paired events")
        require((v["hits"]<=v["targets"]).all() and (v["wrong"]<=v["targets"]).all(),"hits")
        require((v["lag_sum"]<=16*v["targets"]).all() and
                (v["lag_sum"]>=16*(v["targets"]-v["hits"])).all(),"lags")
        require((v["starts"]<=v["fast"]).all() and (v["starts"]<=1100).all(),"starts")
        if mode=="cycle":
            require((v["events"]==10).all() and (v["targets"]==40).all(),"cycle")
            for k in ("targets","hits","lag_sum","wrong","early"):
                check = sum(switches[level,t,u][k] for t in range(400,800,40))
                require(np.allclose(check,v[k],atol=1e-10,rtol=0),"event rollup")
            require(np.array_equal(v["second_hits"],switches[level,440,u]["hits"]),"second")
        total = {k:arr.sum() for k,arr in v.items()}
        n = total["targets"]
        activity.append([mode,level,u,*[int(total[k]) for k in lab.FIELDS
                         if k not in ("loss","early","active_loss")],
                         total["loss"]/176000,total["lag_sum"]/n if n else "",
                         total["active_loss"]/64000 if mode=="cycle" else ""])
    write(out,"activity.csv",["mode","level","method","events","targets","hits","lag_sum",
          "wrong","starts","fast","pre_starts","post_starts","second_hits","mse","mean_lag",
          "active_mse"],activity)
    for (l,t,u),v in switches.items():
        require((v["targets"]==4).all() and (v["hits"]<=4).all() and
                (v["new_hits"]<=v["hits"]).all() and (v["lag_sum"]<=64).all(),"switch")
        timeline.append([l,t,u,*[int(v[k].sum()) for k in lab.EVENT_FIELDS[:-1]],
                         v["early"].sum()/2560])
    write(out,"switches.csv",["level","step","method",*lab.EVENT_FIELDS[:-1],"early_mse"],timeline)
    obs = read(src,"observer.csv")
    keys = [(u,t) for u in ("adaptive_old","adaptive_both") for t in range(400,800,40)]
    for row,(u,t) in zip(obs,keys,strict=True):
        require((row["model"],int(row["step"]))==(u,t),"observer key")
        v = switches["original",t,u]
        require(int(v["hits"].sum())==int(row["reached"]) and
                int(v["new_hits"].sum())==int(row["launched"]),"observer agreement")
        require(sum(int(row["stop_"+s]) for s in ("detector","memory","confirmation","timer"))
                +int(row["launched"])==640,"binary partition")
    (out/"observer.csv").write_bytes((src/"observer.csv").read_bytes())
    for l in lab.r.j.LEVELS:
        for t in range(400,800,40):
            for u,b in CUTS:
                value = estimate(switches[l,t,u]["hits"],switches[l,t,b]["hits"],True)
                coverage.append([l,t,u,b,*value])
    write(out,"coverage.csv",["level","step","method","control","gain_pp","low_pp","high_pp"],coverage)
    for m,l in lab.CASES:
        steps = int(data[m,l,"memory"]["events"].sum()*16)
        metrics = [("all",176000)]
        if steps:
            metrics += [("early",steps),("outside",176000-steps)]
        for metric,size in metrics:
            def losses(method):
                v = data[m,l,method]
                return {"all":v["loss"],"early":v["early"],"outside":v["loss"]-v["early"]}[metric]
            for u,b in PAIRS+(CUTS[1:3] if m=="cycle" else []):
                a,ref = losses(u),losses(b)
                summary.append([m,l,metric,u,b,size,a.sum()/size,ref.sum()/size,*estimate(a,ref)])
    write(out,"summary.csv",["mode","level","metric","method","control","steps","mse",
          "control_mse","gain_pct","low_pct","high_pct"],summary)
    require((len(activity),len(timeline),len(coverage),len(summary))==(122,270,120,288),"row counts")
    cycle = {k:v for k,v in switches.items() if k[0]=="original"}
    levels = lab.r.j.LEVELS
    def pct(a,b,t):
        return estimate(cycle["original",t,a]["hits"],cycle["original",t,b]["hits"],True)
    def gain(m,l,a,b,metric="all"):
        return next(x[8:] for x in summary if x[:5]==[m,l,metric,a,b])
    for policy in ("adaptive","global"):
        a,b = policy+"_both",policy+"_old"
        second = cycle["original",440,a]["hits"].sum()
        later = sum(cycle["original",t,a]["hits"].sum() for t in range(480,800,40))
        point,low,_ = pct(a,b,440)
        checks = {"second":bool(second>=.70*640 and point>=50 and low>0),
                  "later":bool(later>=.65*5120),
                  "cycle":all(gain("cycle","original",a,b,k)[0]>=2 and
                              gain("cycle","original",a,b,k)[1]>0 for k in ("all","early")),
                  "stable":all(data["stable",l,a]["starts"].sum()<=176 for l in levels),
                  "return":all(data["cycle",l,a][k].sum()<=bound for l in levels
                               for k,bound in (("pre_starts",48),("post_starts",64))),
                  "transfer":all(gain(m,l,a,b)[0]>=-1 for m,l in lab.CASES
                                 if (m,l)!=("cycle","original")),
                  "quiet":all(gain(m,l,a,"memory")[0]>=-1 for l in levels for m in ("stable","drift"))}
        if policy=="adaptive":
            checks["vs_Q"] = all(gain(m,l,a,"global_old")[0]>=-1 for m,l in lab.CASES)
            checks["factorial"] = all(pct(a,c,440)[0]>=10 and pct(a,c,440)[1]>0
                                       for c in ("adaptive_prior","adaptive_score"))
        print(policy,checks,"all criteria:",all(checks.values()))
    print("PASS: observer agreement, event rollup, 288 MSE comparisons and 120 coverage contrasts")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--check",action="store_true",help="also compare with the committed archive")
    args = p.parse_args()
    require(args.output.resolve() not in (args.raw.resolve(),lab.ARCH.resolve()),"use a scratch directory")
    aggregate(args.raw,args.output)
    if args.check:
        for name in ("OUTPUTS.sha256","activity.csv","switches.csv","observer.csv","summary.csv","coverage.csv"):
            require((args.output/name).read_bytes()==(lab.ARCH/name).read_bytes().replace(b"\r\n",b"\n"),name)
        print("PASS: exact archived output")
