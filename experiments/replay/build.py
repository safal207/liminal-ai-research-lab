"""Build the portable, offline EXP-015W.1 viewer from checked-in data. Stdlib only."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "results/exp015w1"
TAG = "EXP-015W.p20.original.259000"


def build(dest):
    def detail(name):
        return gzip.decompress((DATA/"detail"/(name+".jsonl.gz")).read_bytes())
    raw = detail("compact")
    with gzip.open(DATA/"manifest.csv.gz","rt") as source:
        expected = next(row["sha256"] for row in csv.DictReader(source) if row["run_id"] == TAG)
    if hashlib.sha256(raw).hexdigest() != expected or len(raw.splitlines()) != 2200:
        raise ValueError("unrecognized journal")
    inputs = []
    for name in ("environment","connections","observers"):
        stream = list(map(json.loads,detail(name).splitlines()))
        if len(stream)!=1200 or any(d["step"]!=i or d["run_id"]!=TAG for i,d in enumerate(stream)):
            raise ValueError("misaligned "+name)
        inputs.append(stream[100:])
    channels = [[e["channels"],c["base_memory"],c["fast_memory"],c["base_weights"],
                 c["fast_weights"],o["signals"]] for e,c,o in zip(*inputs,strict=True)]
    with (DATA/"partition.csv").open() as f:
        table = list(csv.DictReader(f))
    if len(table)!=24 or b"<" in raw or b"\r" in raw:
        raise ValueError("unexpected data layout")
    template = (HERE/"viewer.html").read_text(encoding="utf-8")
    page = template.replace("@@RAW@@",raw.decode("utf-8")).replace("@@SHA@@",expected)
    for k,data in (("TABLE",table),("SENSORS",channels)):
        payload = json.dumps(data,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
        page = page.replace("@@"+k+"@@",payload)
    with dest.open("x",encoding="utf-8",newline="\n") as f:
        f.write(page)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    build(p.parse_args().out)
