"""EXP-015W.1. Read-only decision logs, strict replay and prefix bisection."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
import exp015w as w
from exp015w import require

ARCH = w.v.j.ROOT/"results/exp015w1"
SOURCE = "d92b61dc8cee02c0de5ed1560afc771388327049"
REFERENCE = "c57cd2c9385f87799a9a894f3f49ef9bc1868ff9f19161160334c9b55cb80287"
TAG = "EXP-015W.p20.original.259000"
NAMES = ("global_both","fast","flow","consequence")
SHORT = ("base","fast","V","W")
START, END = 100, w.T
TAU = .0625
TERMS = ("steps","veto","after_reset","helped","tied","hurt","saved","lost",
         "v_loss","w_loss","all_v_loss","all_w_loss")
OBS = w.v.u.OBS


def digest(b):
    return hashlib.sha256(b).hexdigest()


def frozen():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        sha, name = line.split()
        raw = (w.v.j.ROOT/name).read_bytes()
        if name.endswith((".py",".md",".csv",".sha256")):
            raw = raw.replace(b"\r\n",b"\n")
        require(digest(raw)==sha,name)
    return w.load()


def sources():
    with zipfile.ZipFile(w.ARCH/"raw.zip") as archive:
        for line in (w.ARCH/"OUTPUTS.sha256").read_text().splitlines():
            sha, name = line.split()
            require(digest(archive.read(name))==sha,name)
        def rows(name):
            return csv.DictReader(io.StringIO(archive.read(name+".csv").decode()))
        params = {r["method"]:float(r["parameter"]) for r in rows("calibration") if int(r["selected"])}
        require(params["consequence"]==TAU and w.RHO==.95,"W constants")
        data = {(r["mode"],r["level"],int(r["seed"]),r["method"]):
                [float(r[k]) for k in w.WINDOWS] for r in rows("seeds") if r["method"] in NAMES}
    require(len(data)==13440,"W archive size")
    return params,data


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n").encode()


def unique(items):
    result = dict(items)
    require(len(items)==len(result),"duplicate JSON key")
    return result


def decode(raw):
    require(raw.endswith(b"\n"),"line without newline")
    obj = json.loads(raw,object_pairs_hook=unique)
    require(isinstance(obj,dict),"object required")
    return obj


def read(path):
    return gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()


def write_gz(path,raw):
    with path.open("xb") as file, gzip.GzipFile(filename="",mode="wb",mtime=0,fileobj=file,
                                               compresslevel=6) as stream:
        stream.write(raw)


def square(residual, legacy):
    # The original one-off exporter used Python pow. W uses vector products.
    return residual**2 if legacy else residual*residual


def capture(mode,level,seed,votes,p,a,weight,trust,y,legacy=False):
    """Emit the recorded W outputs. One complete decision before each feedback."""
    tag = f"EXP-015W.{mode}.{level}.{seed}"
    last = None
    data = bytearray()
    for i,step in enumerate(range(START,END)):
        common = dict(run_id=tag,seed=seed,step=step)
        prefix = f"{tag}.{step}"
        forecasts = dict(zip(SHORT,p[i].tolist()))
        ballot = {name:"fast" if bit else "base" for name,bit in zip(OBS,votes[i])}
        data.extend(encode(dict(**common,event="decision",event_id=prefix+".d",parent_id=last,
                    source_commit=SOURCE,votes=ballot,trust_before=float(trust[i]),threshold=TAU,
                    v_fast_weight=float(a[i]),w_fast_weight=float(weight[i]),forecast=forecasts)))
        target = float(y[i])
        errors = {k:square(f-target,legacy) for k,f in forecasts.items()}
        credit = min(1.,max(-1.,errors["base"]-errors["V"]))
        after = min(4.,max(0.,w.RHO*float(trust[i])+credit))
        last = prefix+".f"
        data.extend(encode(dict(**common,event="feedback",event_id=last,parent_id=prefix+".d",
                    target=target,squared_error=errors,credit=credit,decay=w.RHO,trust_after=after)))
    return bytes(data)


def number(x):
    return type(x) in (float,int) and math.isfinite(x)


def match(observed, expected, label):
    require(type(observed)==type(expected) and observed==expected,label)


def replay(raw, tag, recorded=None):
    """Consume only B, F, a, three votes and the subsequent y. Recompute W from zero."""
    legacy = tag==TAG and digest(raw)==REFERENCE
    _,mode,level,s = tag.split(".")
    require((mode,level) in w.v.CASES and tag==f"EXP-015W.{mode}.{level}.{int(s)}","run_id")
    seed = int(s)
    n = END-START
    losses = np.empty((n,4))
    flags = np.zeros((n,2),bool)
    reconstructed = np.empty((n,4))
    lines = io.BytesIO(raw)
    q, prev, reset = 0., None, False
    for i,step in enumerate(range(START,END)):
        prefix = f"{tag}.{step}"
        common = dict(run_id=tag,seed=seed,step=step)
        try:
            d = decode(lines.readline())
            votes = d["votes"]
            require(isinstance(votes,dict) and set(votes)==set(OBS) and
                    all(x in ("fast","base") for x in votes.values()),"votes")
            b,f,a = d["forecast"]["base"],d["forecast"]["fast"],d["v_fast_weight"]
            require(all(number(x) for x in (b,f,a)) and 0<=a<=1,"forecast inputs")
            share = a*min(1.,q/TAU)
            pred = dict(base=b,fast=f,V=(1-a)*b+a*f,W=(1-share)*b+share*f)
            expected = dict(**common,event="decision",event_id=prefix+".d",parent_id=prev,
                            source_commit=SOURCE,votes=votes,trust_before=q,threshold=TAU,
                            v_fast_weight=a,w_fast_weight=share,forecast=pred)
            # Exact field set also forbids targets, switch labels and extra metadata.
            require(type(d["step"]) is int and type(d["seed"]) is int and
                    all(type(x) is float for x in (d["trust_before"],d["w_fast_weight"],a,
                        *d["forecast"].values())),"decision types")
            match(d,expected,"decision mismatch")
            veto = a==1 and share==0 and all(x=="fast" for x in votes.values())
            flags[i] = veto,veto and reset
            feedback = decode(lines.readline())
            target = feedback["target"]
            require(type(target) is float and number(target),"target")
            err = {k:square(value-target,legacy) for k,value in pred.items()}
            credit = max(-1.,min(1.,err["base"]-err["V"]))
            after = max(0.,min(4.,.95*q+credit))
            prev = prefix+".f"
            require(type(feedback["step"]) is int and type(feedback["seed"]) is int and
                    all(type(x) is float for x in (feedback["trust_after"],feedback["credit"],
                        *feedback["squared_error"].values())),"feedback types")
            match(feedback,dict(**common,event="feedback",event_id=prev,parent_id=prefix+".d",
                    target=target,squared_error=err,credit=credit,decay=.95,trust_after=after),
                  "feedback mismatch")
            losses[i] = tuple(err.values())
            reconstructed[i] = tuple(pred.values())
            reset, q = q>0 and after==0 and credit<0, after
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as exc:
            raise ValueError(f"{tag} step {step}: {exc}") from exc
    require(not lines.read(),"trailing data")
    if recorded is not None:
        direct, y = recorded[1],recorded[-1]
        require(np.array_equal(direct,reconstructed),"changed predictions")
        require(np.array_equal((direct-y[:,None])**2,losses),"changed losses")
    return losses, flags


def observe(losses,flags,mask):
    """Read-only retrospective observer. Positive savings favour the W veto."""
    selected = mask & flags[:,0]
    v, proposed = losses[:,2],losses[:,3]
    change = v[selected]-proposed[selected]
    return (int(mask.sum()),int(selected.sum()),int((mask & flags[:,1]).sum()),
            int((change>w.EPS).sum()),int((abs(change)<=w.EPS).sum()),int((change< -w.EPS).sum()),
            np.maximum(change,0).sum(),np.maximum(-change,0).sum(),v[selected].sum(),
            proposed[selected].sum(),v[mask].sum(),proposed[mask].sum())


class Index:
    """Index uncompressed line offsets and prefix digests, including prefix zero."""
    def __init__(self,raw):
        self.raw = raw
        self.offset = [0]
        state = hashlib.sha256()
        self.prefix = [state.digest()]
        for line in io.BytesIO(raw):
            state.update(line)
            self.offset.append(self.offset[-1]+len(line))
            self.prefix.append(state.digest())

    def __len__(self):
        return len(self.prefix)-1

    def line(self,i):
        if i>=len(self):
            return None
        return self.raw[self.offset[i]:self.offset[i+1]]

    def export(self):
        return b"".join(encode({"lines":k,"end":end,"sha256":sha.hex()})
                        for k,(end,sha) in enumerate(zip(self.offset,self.prefix)))


def first_difference(a,b):
    # Prefix equality stays false after the first mismatch. A single line need not.
    lo, hi, probes = 0, min(len(a),len(b))+1, 0
    while lo+1<hi:
        mid = (lo+hi)//2
        probes += 1
        if a.prefix[mid]==b.prefix[mid]:
            lo = mid
        else:
            hi = mid
    return (None if lo==len(a)==len(b) else lo),probes


def compare(left,right):
    a,b = Index(read(left)),Index(read(right))
    first, probes = first_difference(a,b)
    info = {"identical":first is None,"prefix_probes":probes}
    if first is not None:
        info["line"] = first+1
        for key,x in (("left",a),("right",b)):
            line = x.line(first)
            if line is None:
                info[key] = "end"
            else:
                try:
                    info[key] = decode(line)
                except ValueError:
                    info[key] = "malformed"
    return info


def check_archive(raw, expected_tag, archive, targets=None, recorded=None):
    if targets is not None:
        require(digest(raw)==targets,"content digest")
    losses,flags = replay(raw,expected_tag,recorded)
    _,mode,level,s = expected_tag.split(".")
    seed = int(s)
    masks = w.masks(w.v.t.switches(seed,mode)[None,:])
    out, worst = {},0.
    for j,key in enumerate(w.WINDOWS):
        mask = masks[key][:,0]
        if not mask.any():
            continue
        sums = losses[mask].sum(0)
        expected = [archive[mode,level,seed,name][j] for name in NAMES]
        worst = max(worst,float(np.max(abs(sums-expected))))
        out[key] = observe(losses,flags,mask)
    require(worst<=1e-9, f"{expected_tag} archived SSE mismatch")
    return out,worst


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    for name in ("check","show","diff"):
        p = sub.add_parser(name)
        p.add_argument("file",type=Path)
        if name=="show":
            p.add_argument("step",type=int,choices=range(START,END),metavar="100..1199")
        elif name=="diff":
            p.add_argument("other",type=Path)
        else:
            p.add_argument("--tag",default=TAG)
    args = parser.parse_args()
    if args.action=="diff":
        info = compare(args.file,args.other)
        print(json.dumps(info,indent=2))
        return 0 if info["identical"] else 1
    raw = read(args.file)
    if args.action=="show":
        idx = Index(raw)
        for k in (0,1):
            event = decode(idx.line((args.step-START)*2+k))
            require(event["step"]==args.step,"wrong step")
            print(json.dumps(event,indent=2))
    else:
        _,archive = sources()
        expected = REFERENCE if args.tag==TAG and digest(raw)==REFERENCE else None
        if expected is None:
            with gzip.open(ARCH/"manifest.csv.gz","rt") as file:
                found = [r for r in csv.DictReader(file) if r["run_id"]==args.tag]
            require(len(found)==1,"run absent from manifest")
            expected = found[0]["sha256"]
        results,worst = check_archive(raw,args.tag,archive,expected)
        print(json.dumps({"max_sse_delta":worst,"windows":{k:dict(zip(TERMS,v))
                         for k,v in results.items()}},indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
