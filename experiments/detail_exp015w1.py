"""Record and replay the sensor-level trace of W / p20 / original / 259000."""
import argparse
from pathlib import Path
import numpy as np
import exp015w1 as r
from exp015w1 import w, require

SEED = 259000
PARTS = ("environment","connections","observers","decisions","consequences")
EXTRA = ("compact","prefixes")
FILES = tuple(name+".jsonl.gz" for name in (*PARTS,*EXTRA))


def detailed(x,mask,y,assets,params):
    """Sidecar records of the frozen council. No hidden sensor values are retained."""
    nets,trees = assets
    model = w.v.u.Council([SEED],nets)
    rng = np.random.default_rng([SEED,104]).integers(3,size=(w.T,1))
    records = {name:bytearray() for name in PARTS}
    old,alpha = np.empty((2,w.T,1,len(w.v.u.METHODS)))
    for k in range(w.T):
        common = dict(run_id=r.TAG,seed=SEED,step=k)
        prefix = f"{r.TAG}.{k}"
        samples = [float(z) if ok else None for z,ok in zip(x[k,0],mask[k,0])]
        records["environment"].extend(r.encode(dict(**common,event="input",event_id=prefix+".e",
            parent_id=f"{r.TAG}.{k-1}.f" if k else None,channels=samples)))
        old[k],alpha[k],group,minority,past = model.predict(x[k],mask[k],rng[k])
        variance = model.pending[2][:,0]
        weights = mask[k,0]/(variance+.01)
        weights /= np.maximum(weights.sum(axis=1,keepdims=True),1e-12)
        records["connections"].extend(r.encode(dict(**common,event="channel_state",
            event_id=prefix+".c",parent_id=prefix+".e",base_memory=model.memory[0,0].tolist(),
            fast_memory=model.memory[1,0].tolist(),base_weights=weights[0].tolist(),
            fast_weights=weights[1].tolist())))
        ballot = dict(zip(r.OBS,["fast" if z else "base" for z in alpha[k,0,3:6]]))
        records["observers"].extend(r.encode(dict(**common,event="votes",event_id=prefix+".o",
            parent_id=prefix+".c",votes=ballot,signals={name:float(getattr(model,name)[0])
            for name in r.OBS},group=w.v.u.GROUPS[int(group[0])],
            minority_weight=float(minority[0]),prior_split=bool(past[0]))))
        if k<r.START:
            records["decisions"].extend(r.encode(dict(**common,event="warmup_forecast",
                event_id=prefix+".d",parent_id=prefix+".o",base=float(old[k,0,0]),fast=float(old[k,0,1]))))
            records["consequences"].extend(r.encode(dict(**common,event="warmup_feedback",
                event_id=prefix+".f",parent_id=prefix+".d",target=float(y[k,0,0]))))
        model.learn(y[k,:,0])
    # V uses only prefixes of these recorded votes. W reads targets with a one-step delay.
    forecasts,weights = w.v.predict(old,alpha,[SEED],trees)[:2]
    base = {name:forecasts[:,:,w.v.METHODS.index(name)] for name in w.BASES}
    a = weights[:,:,-1]
    labels = y[100:,:,0]
    h = w.trust([SEED],base["global_both"],base["flow"],labels)
    output,wt = w.decide(base,a,h,params)
    p = output[:,0,:][:,[w.METHODS.index(name) for name in r.NAMES]]
    args = (alpha[100:,0,3:6],p,a[:,0],wt[:,0],h["consequence"][:,0],labels[:,0])
    raw = r.capture("p20","original",SEED,*args)
    r.replay(raw,r.TAG,args)
    lines = raw.splitlines(keepends=True)
    for d,f in zip(lines[::2],lines[1::2]):
        row = r.decode(d)
        row["parent_id"] = f'{r.TAG}.{row["step"]}.o'
        records["decisions"].extend(r.encode(row))
        records["consequences"].extend(f)
    records["compact"] = raw
    records["prefixes"] = r.Index(raw).export()
    return {key:bytes(val) for key,val in records.items()},args


def play(folder,assets,params):
    """Reconstruct from the five files. The simulator's input generator is not called."""
    data = {part:r.read(folder/(part+".jsonl.gz")) for part in (*PARTS,*EXTRA)}
    chunks = [data[k].splitlines(keepends=True) for k in PARTS]
    require(all(len(c)==w.T for c in chunks),"stream length")
    x = np.zeros((w.T,1,8))
    mask = np.zeros_like(x,bool)
    y = np.empty((w.T,1,1))
    parent = None
    for step,block in enumerate(zip(*chunks)):
        events = [r.decode(line) for line in block]
        for event,suffix in zip(events,"ecodf"):
            require(event["event_id"]==f"{r.TAG}.{step}.{suffix}" and
                    event["step"]==step and event["parent_id"]==parent,"causal chain")
            parent = event["event_id"]
        channels = events[0]["channels"]
        require(len(channels)==8 and all(v is None or r.number(v) for v in channels),"input mask")
        mask[step,0] = [v is not None for v in channels]
        x[step,0] = [0. if v is None else v for v in channels]
        y[step,0,0] = events[-1]["target"]
    # Consume only visible measurements and target sequence. All other fields are assertions.
    restored,_ = detailed(x,mask,y,assets,params)
    for part in data:
        require(restored[part]==data[part],part+" replay differs")
    print("PASS 6000 linked events reconstructed from masked observations and labels")


def record(folder,assets,params,archive):
    x,mask,y,_ = w.v.t.draw([SEED],"p20","original")
    data,args = detailed(x,mask,y,assets,params)
    original = r.read(r.ARCH/"original.jsonl.gz")
    require(r.capture("p20","original",SEED,*args,legacy=True)==original,"original byte identity")
    r.check_archive(original,r.TAG,archive,r.REFERENCE)
    r.check_archive(data["compact"],r.TAG,archive,recorded=args)
    # Independent black-box baseline: the public W path with no instrumentation.
    pred,a,h,labels,_ = w.stream([SEED],"p20","original",assets)
    control,weights = w.decide(pred,a,h,params)
    preds = control[:,0,:][:,[w.METHODS.index(name) for name in r.NAMES]]
    require(np.array_equal(args[1],preds) and np.array_equal(args[3],weights[:,0]),"recorder effect")
    # Change current feedback, all future inputs and every invisible measurement.
    future,target = x.copy(),y.copy()
    future[~mask] = 77.
    future[403:] += 8.
    target[402:] -= 7.
    probe,_ = detailed(future,mask,target,assets,params)
    for part in PARTS:
        stop = 402 if part=="consequences" else 403
        require(data[part].splitlines()[:stop]==probe[part].splitlines()[:stop],
                "information from hidden or future inputs")
    require(data["consequences"].splitlines()[402]!=probe["consequences"].splitlines()[402],
            "missing positive control")
    folder.mkdir(parents=True,exist_ok=False)
    for key,value in data.items():
        r.write_gz(folder/(key+".jsonl.gz"),value)
    print("PASS legacy bytes, W with and without capture, masking and forecast timing")
    play(folder,assets,params)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--play",action="store_true")
    args = p.parse_args()
    models = r.frozen()
    settings,archive = r.sources()
    if args.play:
        play(args.directory,models,settings)
    else:
        record(args.directory,models,settings,archive)
