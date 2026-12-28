"""Fault injection on copies only. Never edit the original trace or the W model."""
import argparse
import csv
import gzip
import io
from itertools import zip_longest
from pathlib import Path
import tempfile
import exp015w1 as r
from exp015w1 import require


def faults(raw):
    lines = raw.splitlines(keepends=True)
    require(len(lines)==2200,"reference size")
    i = 2*(402-100)
    cases = {"equal":lines, "first_removed":lines[1:], "middle_removed":lines[:i]+lines[i+1:],
             "truncated":lines[:-1], "appended":lines+lines[-1:],
             "wrong_order":lines[:i]+lines[i:i+2][::-1]+lines[i+2:],
             "duplicate_line":lines[:i+1]+lines[i:],
             "invalid_json":lines[:i]+[b"{\n"]+lines[i+1:],
             "duplicate_key":lines[:i]+[b'{"step":402,'+lines[i][1:]]+lines[i+1:]}
    for label,pos,key,value in (
            ("early_target",i,"target",1.),("wrong_weight",i,"w_fast_weight",1.),
            ("parent",i,"parent_id","unknown"),("trust",i,"trust_before",.0625),
            ("wrong_response",i+1,"target",2.),("last_credit",-1,"credit",4.),
            ("bad_vote",i,"votes",dict(inner="absent",external="base",boundary="fast"))):
        patched = lines.copy()
        obj = r.decode(patched[pos])
        obj[key] = value
        patched[pos] = r.encode(obj)
        cases[label] = patched
    ref = r.Index(raw)
    results = []
    for label,other in cases.items():
        candidate = b"".join(other)
        linear = next((k for k,(a,b) in enumerate(zip_longest(lines,other)) if a!=b),None)
        index = r.Index(candidate)
        first,n = r.first_difference(ref,index)
        require(first==linear and n<=12,(label,first,linear))
        valid = True
        try:
            r.replay(candidate,r.TAG)
        except ValueError:
            valid = False
        require(valid==(label=="equal"),label+" acceptance")
        results.append((label,first+1 if first is not None else "",n,int(valid)))
    # An otherwise valid vote edit cannot be inferred from downstream forecasts alone.
    # The archived digest must also be compared.
    edited = lines.copy()
    row = r.decode(lines[i])
    row["votes"]["inner"] = "base"
    edited[i] = r.encode(row)
    alt = b"".join(edited)
    r.replay(alt,r.TAG)
    try:
        r.check_archive(alt,r.TAG,{},r.digest(raw))
    except ValueError as ex:
        require(str(ex)=="content digest","unexpected failure")
    else:
        raise AssertionError("digest failed to reject modified vote")
    first,n = r.first_difference(ref,r.Index(alt))
    require(first==i,"vote mismatch position")
    results.append(("valid_vote_digest",first+1,n,0))
    with tempfile.TemporaryDirectory() as work:
        a,b = (Path(work)/name for name in ("left.jsonl","right.jsonl.gz"))
        a.write_bytes(raw)
        r.write_gz(b,b"".join(cases["wrong_weight"]))
        info = r.compare(a,b)
        require(info["line"]==605 and info["left"]["step"]==402 and
                info["right"]["w_fast_weight"]==1. and info["left"]["w_fast_weight"]==0.,
                "mixed gzip and plain diff")
    return results


def main(folder,out):
    data = r.read(folder/"compact.jsonl.gz")
    require(r.Index(data).export()==r.read(folder/"prefixes.jsonl.gz"),"index parity")
    with gzip.open(folder.parent/"manifest.csv.gz","rt") as source:
        expected = next(row["sha256"] for row in csv.DictReader(source) if row["run_id"]==r.TAG)
    require(r.digest(data)==expected,"one seed vs full batch")
    old = r.read(r.ARCH/"original.jsonl.gz")
    require(r.digest(old)==r.REFERENCE,"old bytes")
    pairs = list(zip(old.splitlines(True),data.splitlines(True),strict=True))
    require(all(a==b for a,b in pairs[::2]),"legacy decisions")
    changed = [r.decode(a)["step"] for a,b in pairs if a!=b]
    require(changed==[113,391,512],"known legacy last-digit differences")
    rows = faults(data)
    with out.open("x",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["case","first_line","probes","accepted"])
        writer.writerows(rows)
    print("PASS",len(rows)-1,"faults rejected, exact reference accepted, indexed vs linear search")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("detail",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    main(args.detail,args.out)
