"""Develop on phase 140 exclusively, then lock the search and six fits."""
from pathlib import Path
import hashlib,json,numpy as np,pandas as pd
from experiments import exp013 as old, edges014 as ed, tiny014 as tiny

OUT=Path('results/exp014')
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def regress(X):
    # Centre plus unweighted neighbor means, permutation invariant. No edge filter inputs.
    return np.column_stack([np.ones(len(X)),X[:,0,[1,6]],X[:,1:,1:6].mean(1),
                            (X[:,1:,2]*X[:,1:,4]*X[:,1:,5]).mean(1)])

def train(out=OUT):
    out.mkdir(exist_ok=True,parents=True)
    ed.checks(); tiny.checks(); old.checks()
    ref=digest('experiments/exp013.py')
    assert ref=='63b808a28fe6a523322d2cd5ba11b521cd0ca50b46cee2bd48c15cc19ffe117c'
    X=[]; Y=[]; dev={}
    for s in old.SCENARIOS:
        y,x,rep,v=ed.episode(s,140,8)
        assert np.all(v.sum(0)==48)
        bank,_,f=ed.stream(x,rep)
        X.append(f[v]); Y.append((y[v]-x[v]).astype(np.float32))
        dev[s]=(y,v,{True:bank})
    X=np.concatenate(X); Y=np.concatenate(Y)
    assert X.shape==(147456,5,10) and np.isfinite(X).all()
    ids=['full','B','B1','B2']
    df=old.evaluate(dev,ids,'dev',True)
    branch=min([old.rank(df,c) for c in ('B1','B2')],key=old.key)['config']
    kids=[branch+'1',branch+'2']
    df=pd.concat([df,old.evaluate(dev,kids,'dev')],ignore_index=True)
    del dev
    ranks=[old.rank(df,c) for c in ids+kids]
    decision=dict(phase=140,branch=branch,ids=ids+kids,ranks=ranks,
                  winner=min(ranks,key=old.key)['config'],training_positions=len(X))
    df.to_csv(out/'development.csv',index=False)
    print('Binary',decision,flush=True)
    R=regress(X)
    weights={'ridge':np.linalg.solve(R.T@R+np.eye(R.shape[1]),R.T@Y)}
    trace=[]
    for kind in ('hybrid','transformer'):
        if kind=='transformer':
            X[...,8:]=0
        for seed in tiny.INITS:
            net,loss=tiny.fit(X,Y,seed)
            for name,val in net.items():
                weights[f'{kind}_{seed}_{name}']=val
            print('Train',kind,seed,loss,flush=True)
            trace.extend(dict(model=kind,init=seed,epoch=i+1,training_mse=l) for i,l in enumerate(loss))
    np.savez(out/'weights.npz',**weights)
    pd.DataFrame(trace).to_csv(out/'training.csv',index=False)
    files=['experiments/'+p+'.py' for p in ['exp013','edges014','train014','tiny014']]
    decision['hashes']={str(p).replace(chr(92),'/'):digest(p) for p in files+[out/'PROTOCOL.md',out/'weights.npz',out/'development.csv',out/'training.csv']}
    (out/'decision.json').write_text(json.dumps(decision,indent=2,default=lambda v:v.item())+'\n',encoding='utf-8')
    print('Locked',decision['winner'],flush=True)
if __name__=='__main__': train()
