from __future__ import annotations

# CPU-only synthetic micro-pilot; preregistered choices for this single run.
# Primary: C11 - C01 NLL <= -0.10 nats over first 32 after A return;
# all 5 paired seeds must have correct sign. Guardrails: C11 no worse than
# C01 by >0.02 nats over initial A, late B, late return. Also report
# interaction and no-recurrence negative control, never tune to their scores.
import hashlib
import json
import platform
import time
import numpy as np

SEEDS = (13, 37, 71, 103, 163)
G, Q, K, T, D, V = 2, 8, 8, 3, 24, 19
BATCH, STEPS = 64, 250
SEGMENT, EARLY, RATE, BLEND, SMOOTH = 512, 32, .20, .45, .5
CELLS = ((0,0),(0,1),(1,0),(1,1))
KEYS = tuple(f'M{m}F{f}' for m,f in CELLS)
ROW = np.arange(BATCH)
CAUSAL = np.tri(T, dtype=bool)

def softmax(z):
    p = np.exp(z-z.max(axis=-1,keepdims=True))
    return p/p.sum(axis=-1,keepdims=True)

def tokens(project, cue):
    project, cue = np.broadcast_arrays(project, cue)
    return np.stack((project, 2+cue, np.full_like(cue,V-1)),axis=-1)

def init(seed):
    rng = np.random.default_rng(seed)
    def w(shape): return rng.normal(0,.15,shape)
    weights = {'E':w((V,D)), 'P':w((T,D)), 'Q':w((D,D)), 'K':w((D,D)),
               'V':w((D,D)), 'O':w((D,D)), 'F':w((D,D)), 'G':w((D,D)),
               'Y':w((D,K))}
    return weights

def compute(weights, x):
    E,P,Wq,Wk,Wv,Wo,W1,W2,U = weights.values()
    h = E[x] + P
    q,k,v = h@Wq,h@Wk,h@Wv
    a = softmax(np.where(CAUSAL,(q@k.swapaxes(-1,-2))/np.sqrt(D),-np.inf))
    mix = a@v
    r = h+mix@Wo
    ff = np.tanh(r@W1)
    final = r+ff@W2
    return final@U, (h,q,k,v,a,mix,r,ff,final)

def fweight(w, x, y):
    _,_,Wq,Wk,Wv,Wo,W1,W2,U = w.values()
    logits,(h,q,k,v,a,mix,r,ff,final) = compute(w,x)
    e = softmax(logits[:,-1,:])
    loss = -np.log(e[ROW,y]).mean()
    e[ROW,y] -= 1
    e /= len(y)
    dU = final[:,-1,:].T @ e
    dfinal = np.zeros_like(final)
    dfinal[:,-1,:] = e @ U.T
    flat = lambda x: x.reshape(-1,D)
    dW2 = flat(ff).T@flat(dfinal)
    dff = (dfinal@W2.T)*(1-ff**2)
    dW1 = flat(r).T@flat(dff)
    dr = dfinal+dff@W1.T
    dWo = flat(mix).T@flat(dr)
    dmix = dr@Wo.T
    da = dmix@v.swapaxes(-1,-2)
    dv = a.swapaxes(-1,-2)@dmix
    dz = a*(da-(da*a).sum(axis=-1,keepdims=True))/np.sqrt(D)
    dq = dz@k
    dk = dz.swapaxes(-1,-2)@q
    hflat = flat(h)
    dWq,dWk,dWv = hflat.T@flat(dq), hflat.T@flat(dk), hflat.T@flat(dv)
    dh = dr+dq@Wq.T+dk@Wk.T+dv@Wv.T
    dE = np.zeros_like(w['E'])
    np.add.at(dE,x,dh)
    grads = dict(zip(w, (dE,dh.sum(axis=0),dWq,dWk,dWv,dWo,dW1,dW2,dU)))
    return loss, grads

def sanity_gradient(w):
    rng = np.random.default_rng(42)
    x = tokens(rng.integers(G,size=BATCH),rng.integers(Q,size=BATCH))
    y = rng.integers(K,size=BATCH)
    _, grads = fweight(w,x,y)
    for name in w:
        ix = np.unravel_index(abs(grads[name]).argmax(), w[name].shape)
        old = w[name][ix]
        eps = 1e-5
        w[name][ix] = old+eps
        plus, _ = fweight(w,x,y)
        w[name][ix] = old-eps
        minus, _ = fweight(w,x,y)
        w[name][ix] = old
        assert np.isclose(grads[name][ix], (plus-minus)/(2*eps), atol=1e-7), name
    # Mutating token 2 (relative future for positions 0 and 1) cannot alter earlier logits.
    changed = x.copy(); changed[:,-1] = 3
    assert np.array_equal(compute(w,x)[0][:,:2], compute(w,changed)[0][:,:2])

def train(seed):
    # Source-task maps independent of all test maps. No test adaptation of base weights.
    rng = np.random.default_rng(seed+3000)
    w = init(seed)
    if seed == SEEDS[0]: sanity_gradient(w)
    maps = np.array([rng.permutation(K) for _ in range(G)])
    before = after = None
    for step in range(STEPS):
        p = rng.integers(G,size=BATCH)
        q = rng.integers(Q,size=BATCH)
        y = maps[p,q]
        loss, dw = fweight(w,tokens(p,q),y)
        if step == 0: before = float(loss)
        if step == STEPS-1: after = float(loss)
        for key in w: w[key] -= .08*dw[key]
    return w, [before,after]

def make_stream(seed, recurrence):
    rng = np.random.default_rng(seed+7000)
    maps = np.array([rng.permutation(K) for _ in range(3)])
    # A and B have balanced answer marginals but independent conditional maps;
    # all prompts contain an explicit, observable project token.
    def phase(p, m):
        cues = np.tile(np.arange(Q),SEGMENT//Q)
        rng.shuffle(cues)
        noise = rng.random(SEGMENT)<.12
        corrupt = rng.integers(K,size=SEGMENT)
        y = np.where(noise,corrupt,m[cues])
        return np.full_like(cues,p), cues, y
    phases = (phase(0,maps[0]),phase(1,maps[1]),phase(0,maps[0] if recurrence else maps[2]))
    return tuple(np.concatenate(a) for a in zip(*phases))

def bench(logits, p, q, y, memory, feedback):
    count = np.zeros((G,Q,K))
    feedback_state = np.zeros((Q,K))
    out = []
    for i,(project,cue,label) in enumerate(zip(p,q,y)):
        if i and i%SEGMENT==0:
            # Same shapes/mathematical ops and explicit reset boundary for both.
            count *= memory
        row=count[project,cue]
        cache=(row+SMOOTH)/(row.sum()+K*SMOOTH)
        base=softmax(logits[i]+feedback*feedback_state[cue])
        prob=(1-BLEND)*base+BLEND*cache
        out.append(-np.log(prob[label]))
        # Post-prediction updates. Base logits do not see targets.
        row[label]+=1
        g=base.copy(); g[label]-=1
        # gradient of actual mixture NLL wrt the parametric feedback logits.
        feedback_state[cue]-=RATE*((1-BLEND)*base[label]/prob[label])*g
    out=np.asarray(out)
    def mean(a,b): return float(out[a:b].mean())
    return {'A_avg':mean(0,SEGMENT),
            'B_early':mean(SEGMENT,SEGMENT+EARLY),
            'B_late':mean(2*SEGMENT-EARLY,2*SEGMENT),
            'A_return_early':mean(2*SEGMENT,2*SEGMENT+EARLY),
            'A_return_late':mean(3*SEGMENT-EARLY,3*SEGMENT),
            'overall':float(out.mean())}

def run():
    t0=time.perf_counter()
    res = {}
    parameters = sum(x.size for x in init(0).values())
    for seed in SEEDS:
        w, losses = train(seed)
        item={'pretraining_batch_NLL':losses}
        for entry,recur in [('A_B_A',True),('A_B_C_same_observed_id',False)]:
            p,q,y = make_stream(seed,recur)
            lg=compute(w,tokens(p,q))[0][:,-1,:].copy()
            outs={f'M{m}F{f}':bench(lg,p,q,y,m,f) for m,f in CELLS}
            # Prior history must not affect phase A. Exact deterministic run check.
            for f in (0,1): assert outs[f'M0F{f}']['A_avg']==outs[f'M1F{f}']['A_avg']
            item[entry]=outs
        res[str(seed)]=item
    summary={}
    for entry in ['A_B_A','A_B_C_same_observed_id']:
        ds=[r[entry] for r in res.values()]
        sr={}
        for metric in ds[0][KEYS[0]]:
            arrays={key:np.array([d[key][metric] for d in ds]) for key in KEYS}
            me=arrays['M1F1']-arrays['M0F1']
            fe=arrays['M1F1']-arrays['M1F0']
            interaction=me-(arrays['M1F0']-arrays['M0F0'])
            sr[metric]={'mean_NLL':{k:float(a.mean()) for k,a in arrays.items()},
                        'carry_given_feedback_nats':float(me.mean()),
                        'carry_given_feedback_by_seed':me.tolist(),
                        'feedback_given_carry_nats':float(fe.mean()),
                        'interaction_nats':float(interaction.mean())}
        summary[entry]=sr
    aa=summary['A_B_A']
    score=aa['A_return_early']['carry_given_feedback_nats']
    verdict={'primary_pass':score <= -.10 and all(n<0 for n in aa['A_return_early']['carry_given_feedback_by_seed']),
             'guardrails_pass':all(aa[m]['carry_given_feedback_nats']<=.02 for m in ['A_avg','B_late','A_return_late'])}
    print(json.dumps({'parameters_frozen_base':parameters,
                      'position_scores':len(SEEDS)*2*len(CELLS)*3*SEGMENT,
                      'NLL_unit':'nats per synthetic target symbol',
                      'seed_results':res,'summary':summary,
                      'verdict':verdict,'wall_seconds':time.perf_counter()-t0,
                      'numpy_version':np.__version__,'python_version':platform.python_version()},indent=2))

if __name__ == '__main__': run()
