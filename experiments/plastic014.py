"""Training-only interventions with test-time equivalence to tiny014."""
import numpy as np,pandas as pd, argparse, json
from concurrent.futures import ProcessPoolExecutor
from experiments.train014 import OUT,digest
from experiments import exp013 as old,edges014 as ed,tiny014 as tiny
from experiments.tiny014 import D,H,F,R,norm,backnorm

SEEDS=tuple(range(1431,1437))
VARIANTS=('base','guide','plastic','joint')
# Same equations as tiny014.net, with one optional constant attention bias.
def net(X,p,target=None,log_prior=None):
    n,L,_=X.shape
    x=X.reshape(n*L,F)@p['E']
    centre=x[::L]
    q=(centre@p['Q']).reshape(n,1,H,R)
    k=(x@p['K']).reshape(n,L,H,R)
    v=(x@p['V']).reshape(n,L,H,R)
    logits=np.einsum('bihr,bjhr->bjh',q,k)*(R**-.5)
    if log_prior is not None:
        logits+=log_prior[...,None]
    attn=np.exp(logits-logits.max(1,keepdims=True))
    attn/=attn.sum(1,keepdims=True)
    joined=np.einsum('blh,blhr->bhr',attn,v).reshape(n,D)
    z,s=norm(centre+joined@p['O'])
    h=np.tanh(z@p['A']+p['a'])
    u,t=norm(z+h@p['B']+p['b'])
    pred=(u@p['C']+p['c']).ravel()
    if target is None:
        return pred
    diff=pred-target
    g=diff[:,None]*(2/n)
    grads={'C':u.T@g,'c':g.sum(0)}
    g=backnorm(g@p['C'].T,u,t)
    grads.update(B=h.T@g,b=g.sum(0))
    gh=(g@p['B'].T)*(1-h*h)
    grads.update(A=z.T@gh,a=gh.sum(0))
    g=backnorm(g+gh@p['A'].T,z,s)
    grads['O']=joined.T@g
    gj=(g@p['O'].T).reshape(n,1,H,R)
    gv=(gj*attn[...,None]).reshape(-1,D)
    ga=(gj*v).sum(-1)
    gl=(attn*(ga-(ga*attn).sum(1,keepdims=True))*(R**-.5))[...,None]
    gq=(gl*k).sum(1).reshape(n,D)
    gk=(gl*q).reshape(-1,D)
    grads.update(Q=centre.T@gq,K=x.T@gk,V=x.T@gv)
    gx=gk@p['K'].T+gv@p['V'].T
    gx[::L]+=g+gq@p['Q'].T
    grads['E']=X.reshape(-1,F).T@gx
    return (diff**2).mean(),grads


def adjust(update,gradient,trace):
    scale=1.+.5*np.sign(trace*gradient)
    moved=update*scale
    before=np.linalg.norm(update)
    if before>0:
        moved*=before/np.linalg.norm(moved)
    return moved

def checks():
    rng=np.random.default_rng(14016)
    X=rng.normal(size=(9,5,10))
    Y=rng.normal(size=9)
    b=rng.normal(size=(9,5))
    p=tiny.init(171,np.float64)
    assert sum(a.size for a in p.values() if a.ndim==2)==1284
    np.testing.assert_array_equal(net(X,p),tiny.net(X,p))
    _,g=net(X,p,Y,b)
    for k,z in p.items():
        delta=rng.normal(size=z.shape); delta/=np.linalg.norm(delta)
        plus=net(X,dict(p,**{k:z+delta*1e-5}),Y,b)[0]
        minus=net(X,dict(p,**{k:z-delta*1e-5}),Y,b)[0]
        assert abs((plus-minus)/2e-5-(delta*g[k]).sum())<1e-6
        np.testing.assert_allclose(np.linalg.norm(adjust(z,g[k],delta)),np.linalg.norm(z),rtol=1e-10)
    print('PASS guided gradient, matrix update norm, identical unguided network',flush=True)

def examples():
    X=[]; Y=[]
    for s in old.SCENARIOS:
        y,x,rep,v=ed.episode(s,140,8)
        f=ed.stream(x,rep)[2]
        X.append(f[v]); Y.append((y[v]-x[v]).astype(np.float32))
    X=np.concatenate(X); Y=np.concatenate(Y)
    assert len(X)==147456
    prior=np.log(np.maximum(X[...,9],np.float32(.05)))
    prior[:,0]=0
    X[...,8:]=0
    return X,Y,prior

def fit(data,seed,kind):
    X,Y,prior=data
    rng=np.random.default_rng(seed+10000)
    p=tiny.init(seed)
    m={k:np.zeros_like(v) for k,v in p.items()}
    v={k:np.zeros_like(w) for k,w in p.items()}
    traces={k:np.zeros_like(w) for k,w in p.items() if w.ndim==2}
    step=0; losses=[]; changes=0.; normerr=0.
    for epoch,lr in enumerate([.003,.002,.001,.0005],1):
        order=rng.permutation(len(Y))
        total=0.
        for start in range(0,len(order),512):
            ii=order[start:start+512]
            lam=max(0.,1-step/(3*288-1))
            b=prior[ii]*lam if kind in ('guide','joint') and lam>0 else None
            loss,grads=net(X[ii],p,Y[ii],b)
            total+=float(loss)*len(ii)
            step+=1
            for key,g in grads.items():
                m[key]=.9*m[key]+.1*g
                v[key]=.999*v[key]+.001*g*g
                delta=lr*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
                if kind in ('plastic','joint') and key in traces:
                    h=traces[key]
                    result=adjust(delta,g,h)
                    changes+=float(np.linalg.norm(result-delta))
                    normerr=max(normerr,abs(float(np.linalg.norm(result)-np.linalg.norm(delta))))
                    traces[key]=.9*h+.1*np.sign(g)
                    delta=result
                p[key]-=delta
        losses.append(total/len(Y))
    assert np.isfinite(losses).all() and normerr<1e-6 and b is None and step==1152
    return p,losses,changes,normerr

def fit_group(seed):
    rows=[]; weights={}
    for variant in VARIANTS:
        p,losses,changes,normerr=fit(CACHE,seed,variant)
        if variant=='base':
            base=p
            if seed in tiny.INITS:
                with np.load(OUT/'weights.npz',allow_pickle=False) as archive:
                    for key,a in p.items():
                        np.testing.assert_allclose(a,archive[f'transformer_{seed}_{key}'],rtol=1e-5,atol=1e-6)
        displacement=float(np.sqrt(sum(((base[k]-w)**2).sum() for k,w in p.items())))
        rows.append(dict(init=seed,variant=variant,displacement=displacement,step_change_sum=changes,
                         max_norm_error=normerr,**{f'epoch{i+1}':v for i,v in enumerate(losses)}))
        for key,a in p.items(): weights[f'{variant}_{seed}_{key}']=a
        print(seed,variant,round(losses[-1],5),round(displacement,5),flush=True)
    return weights,rows

def setup(data):
    global CACHE
    CACHE=data

def train(workers):
    checks()
    data=examples()
    weights={}; rows=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(data,)) as pool:
        for bundle,group in pool.map(fit_group,SEEDS):
            weights.update(bundle); rows.extend(group)
    np.savez(OUT/'plastic_weights.npz',**weights)
    pd.DataFrame(rows).to_csv(OUT/'plastic_training.csv',index=False)
    files=['experiments/'+p+'.py' for p in ('plastic014','tiny014','edges014','exp013')]
    files+=['results/exp014/'+f for f in ('plastic_weights.npz','plastic_training.csv','PLASTICITY.md')]
    (OUT/'plastic_lock.json').write_text(json.dumps({f:digest(f) for f in files},indent=2)+'\n')
    print('PASS 24 fits. First three controls matched. Training locked.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=1)
    train(parser.parse_args().workers)
