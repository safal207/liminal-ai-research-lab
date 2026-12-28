"""EXP-015W. Assess the last revealed consequences of trusting the frozen V proposal."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import exp015v as v
from exp015v import EPS, T, first_failure, require

ARCH = v.j.ROOT / "results/exp015w"
CALIBRATION = list(range(258000, 258096))
SEEDS = list(range(259000, 259160))
BASES = ("global_both", "fast", "half", *v.u.OBS, "equal", "council", "counts", "flow")
GATES = ("cap", "unsigned", "random_sign", "last", "cumulative", "consequence")
METHODS = BASES + GATES
WINDOWS = ("full", "quiet", "first", "repeat_loss")
CUTS = ("no_proposal", "retained", "same_forecast", "better", "tied", "worse")
STATS = (*CUTS, "v_high", "w_high", "v_weight", "w_weight", "v_loss", "w_loss",
         "saved", "lost", "high_saved", "high_lost")
GRID = {m: (tuple(k/16 for k in range(17)) if m == "cap" else
            (0., *(2.**k for k in range(-6, 7)))) for m in GATES}
RHO = .95
LIMIT = .75


def load():
    for line in (ARCH/"FROZEN.sha256").read_text().splitlines():
        digest, path = line.split()
        raw = (v.j.ROOT/path).read_bytes().replace(b"\r\n", b"\n")
        require(hashlib.sha256(raw).hexdigest() == digest, path)
    prior = v.TRAIN + v.SEEDS + v.u.SEEDS
    require(len(set(SEEDS+CALIBRATION)) == 256 and not set(prior).intersection(SEEDS+CALIBRATION),
            "holdout isolation")
    return v.load(), json.loads((v.ARCH/"models.json").read_text())


def masks(steps):
    n = len(steps)
    time = np.arange(100, T)[:,None]
    full = np.ones((T-100,n),bool)
    result = {"full":full, "quiet":np.broadcast_to((time<400) | (time>=800), full.shape)}
    for key, switches in (("first",steps[:,:1]), ("repeat_loss",steps[:,1:])):
        active = np.zeros_like(full)
        active[switches[:,:,None]-100+np.arange(16),np.arange(n)[:,None,None]] = True
        require((active.sum(0)==16*switches.shape[1]).all(), "window size")
        result[key] = active
    require((result["quiet"].astype(int)+result["first"]+result["repeat_loss"] <= 1).all(), "overlap")
    return result


def trust(seeds, base, proposal, labels):
    """Write all pre-decision states before applying any feedback at this step."""
    require(base.shape == proposal.shape == labels.shape, "aligned inputs")
    signs = np.stack([np.random.default_rng([s,106]).choice([-1.,1.],size=len(base))
                      for s in seeds],axis=1)
    history = np.empty((len(base),5,len(seeds)))
    decay = np.array([RHO,RHO,0.,1.,RHO])[:,None]
    q = np.zeros_like(history[0])
    for k in range(len(base)):
        history[k] = q
        # The unmodified V and B run even when W does not follow V.
        d = np.clip((base[k]-labels[k])**2 - (proposal[k]-labels[k])**2,-1.,1.)
        update = np.stack((abs(d), signs[k]*abs(d), d, d, d))
        q = np.clip(decay*q + update,0.,4.)
    return dict(zip(GATES[1:],history.transpose(1,0,2)))


def weight(name, param, a, histories):
    if name == "cap":
        return np.minimum(a,param)
    if param == 0:
        return np.zeros_like(a)
    return a*np.minimum(1.,histories[name]/param)


def stream(seeds, mode, level, assets):
    nets, trees = assets
    old, weights, y, steps = v.trajectory(seeds,nets,mode,level)
    all_preds, all_weights = v.predict(old,weights,seeds,trees)[:2]
    pred = {name:all_preds[:,:,v.METHODS.index(name)] for name in BASES}
    a = all_weights[:,:,-1]
    y = y[100:,:,0]
    history = trust(seeds,pred["global_both"],pred["flow"],y)
    return pred, a, history, y, masks(steps)


def mix(pred, w):
    return (1-w)*pred["global_both"] + w*pred["fast"]


def select(records):
    """Enumerate the grid. Prediction loss need not be monotone in the threshold."""
    selected, rows = {}, []
    for name in GATES:
        values = []
        for param in GRID[name]:
            g, r = records[name,param]
            require(len(g)==18 and len(r)==6, "calibration conditions")
            worst, objective = max(g), float(np.mean(r))
            allowed = worst <= LIMIT
            values.append((param,worst,objective,allowed))
        best = min((z for z in values if z[3]),key=lambda z:round(z[2],12))
        selected[name] = best[0]
        rows.extend((name,*x[:3],int(x[3]),int(x==best)) for x in values)
    return selected, rows


def calibrate(assets):
    records = {(m,p):([],[]) for m in GATES for p in GRID[m]}
    for mode, level in v.CAL:
        pred, a, history, y, windows = stream(CALIBRATION,mode,level,assets)
        baseline = (pred["global_both"]-y)**2
        keys = ["full","quiet"]+([] if mode=="stable" else ["repeat_loss"])
        denom = [baseline[windows[k]].sum() for k in keys]
        for (m,p), (guard, ratios) in records.items():
            error = (mix(pred,weight(m,p,a,history))-y)**2
            scores = [error[windows[k]].sum()/d for k,d in zip(keys,denom)]
            guard.extend(100*(x-1) for x in scores[:2])
            ratios.extend(scores[2:])
        print("calibrate", mode, level, flush=True)
    return select(records)


def decide(pred, a, history, params):
    weights = {m:weight(m, params[m], a, history) for m in GATES}
    require(all(((0<=w) & (w<=a)).all() for w in weights.values()), "bounded trust")
    forecasts = np.stack([*pred.values(),*[mix(pred,weights[m]) for m in GATES]],axis=-1)
    require(np.isfinite(forecasts).all() and tuple(pred)==BASES, "forecast columns")
    return forecasts, weights["consequence"]


def simulate(seeds, mode, level, assets, params):
    pred, a, history, y, windows = stream(seeds,mode,level,assets)
    forecast, w = decide(pred,a,history,params)
    loss = (forecast-y[:,:,None])**2
    totals = [(loss*windows[k][:,:,None]).sum(0) for k in WINDOWS]
    rows = [(mode,level,seed,method,*(x[c,j] for x in totals))
            for c,seed in enumerate(seeds) for j,method in enumerate(METHODS)]
    vl, wl = loss[:,:,METHODS.index("flow")],loss[:,:,-1]
    delta = vl-wl
    # Matched forecasts, passive binary localization only. No future information
    # enters the trust gate or the shadow models from this instrumentation.
    changed = np.abs(pred["flow"]-forecast[:,:,-1])>EPS
    gates = np.stack((a>0, w<a, changed, changed & (delta>EPS)))
    cuts = first_failure(gates.reshape(4,-1)).reshape(a.shape)
    require(np.array_equal(cuts == 4,changed & (delta>EPS)), "binary localization")
    saved, lost = np.maximum(0,delta), np.maximum(0,-delta)
    stats = (cuts==0, cuts==1, cuts==2, cuts==4, (cuts==3)&(delta>=-EPS),
             (cuts==3)&(delta< -EPS), a>.75, w>.75, a, w, vl, wl, saved, lost,
             saved*(a>.75),lost*(a>.75))
    trace = []
    for name, window in windows.items():
        if not window.any():
            continue
        vectors = [(x*window).sum(0) for x in stats]
        trace.extend((mode,level,seed,name,*(x[c] for x in vectors)) for c,seed in enumerate(seeds))
    return rows, trace


def self_test(assets):
    b = np.array([[1.],[0.],[0.],[0.],[0.],[2.]])
    proposal = np.array([[0.],[0.],[1.],[0.],[20.],[0.]])
    z = np.zeros_like(b)
    q = trust([1311], b, proposal, z)
    require(np.allclose(q["consequence"].ravel(),[0,1,.95,0,0,0]),"credit, decay and debit")
    require(q["unsigned"][-1,0]>1 and q["cumulative"][2,0]==1., "controls")
    require(trust([1311],10*b,proposal,z)["consequence"][1,0]==1., "outlier bound")
    require((weight("consequence",0,b,q)==0).all(), "zero control")
    seeds = [1311,1312]
    nets, trees = assets
    x,m,y,_ = v.t.draw(seeds,"jitter","weak")
    x,m,y = x[:444],m[:444],y[:444]
    params = {name:.5 for name in GATES}

    def replay(ids,x,m,y):
        p, al = v.u.replay(ids,nets,x,m,y)[:2]
        out, w = v.predict(p,al,ids,trees)[:2]
        ref = {k:out[:,:,v.METHODS.index(k)] for k in BASES}
        h = trust(ids,ref["global_both"],ref["flow"],y[100:,:,0])
        return decide(ref,w[:,:,-1],h,params)
    normal = replay(seeds,x,m,y)
    noisy, alt = x.copy(), y.copy()
    noisy[~m] = 45.
    noisy[426:] += 8
    alt[425:] -= 7
    changed = replay(seeds,noisy,m,alt)
    solo = replay(seeds[:1],x[:,:1],m[:,:1],y[:,:1])
    for a,c,d in zip(normal,changed,solo):
        require(np.array_equal(a[:326],c[:326]),"hidden data, future or target leakage")
        require(np.allclose(a[:,:1],d,rtol=0,atol=EPS),"seed isolation")
    records, _ = simulate(seeds,"p20","original",assets,params)
    ref = dict(v.simulate(seeds,"p20","original",nets,trees)[0])
    for row in records:
        if row[3] in BASES:
            require(np.allclose([row[4],row[7],row[5]],ref[row[:4]][:3],rtol=0,atol=1e-9),
                    "V parity")
    print("PASS reward, forgetting, clipping, hidden feedback, isolation, paired V replay")


def run(folder, assets):
    folder.mkdir(exist_ok=True,parents=True)
    with (folder/"calibration.csv").open("x",newline="") as file:
        params, grid = calibrate(assets)
        log = csv.writer(file,lineterminator="\n")
        log.writerow(["method","parameter","worst_excess_pct","mean_ratio","eligible","selected"])
        log.writerows(grid)
    print("parameters",params,flush=True)
    with (folder/"seeds.csv").open("x",newline="") as a, (folder/"trace.csv").open("x",newline="") as b:
        scores, trace = (csv.writer(f,lineterminator="\n") for f in (a,b))
        scores.writerow([*v.KEY,"method",*WINDOWS])
        trace.writerow([*v.KEY,"window",*STATS])
        for mode,level in v.CASES:
            totals, events = simulate(SEEDS,mode,level,assets,params)
            scores.writerows(totals)
            trace.writerows(events)
            print("evaluate",mode,level,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--self-test",action="store_true")
    args = p.parse_args()
    require(args.self_test or args.out,"supply --self-test or --out DIRECTORY")
    networks = load()
    self_test(networks)
    if not args.self_test:
        run(args.out,networks)
