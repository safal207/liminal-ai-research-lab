"""One Transformer encoder layer for a five-token set. NumPy, CPU.
Only the centre row of attention is needed for the final centre readout.
No positional encodings: the four neighbor tokens are exchangeable.
"""
import numpy as np
D, H, F = 12, 2, 10
R = D//H
INITS = (1431, 1432, 1433)

def init(seed,dtype=np.float32):
    rng=np.random.default_rng(seed)
    def w(m,n,gain=1.):
        return (rng.normal(size=(m,n))*gain*np.sqrt(2/(m+n))).astype(dtype)
    return dict(E=w(F,D),Q=w(D,D),K=w(D,D),V=w(D,D),O=w(D,D),
                A=w(D,2*D),a=np.zeros(2*D,dtype=dtype),B=w(2*D,D),
                b=np.zeros(D,dtype=dtype),C=w(D,1,.1),c=np.zeros(1,dtype=dtype))

def norm(x):
    z=x-x.mean(-1,keepdims=True)
    s=1/np.sqrt((z*z).mean(-1,keepdims=True)+1e-5)
    return z*s,s

def backnorm(g,z,s):
    return s*(g-g.mean(-1,keepdims=True)-z*(g*z).mean(-1,keepdims=True))

def net(X,p,target=None):
    n,L,_=X.shape
    x=X.reshape(n*L,F)@p['E']
    centre=x[::L]
    q=(centre@p['Q']).reshape(n,1,H,R)
    k=(x@p['K']).reshape(n,L,H,R)
    v=(x@p['V']).reshape(n,L,H,R)
    logits=np.einsum('bihr,bjhr->bjh',q,k)*(R**-.5)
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

def checks():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(7,5,F))
    y=rng.normal(size=7)
    p=init(3,np.float64)
    _,grads=net(X,p,y)
    maxerr=0.
    for name,value in p.items():
        direction=rng.normal(size=value.shape)
        direction/=np.linalg.norm(direction)
        plus=net(X,dict(p,**{name:value+1e-5*direction}),y)[0]
        minus=net(X,dict(p,**{name:value-1e-5*direction}),y)[0]
        maxerr=max(maxerr,abs((plus-minus)/2e-5-(grads[name]*direction).sum()))
    assert maxerr<1e-6,maxerr
    np.testing.assert_allclose(net(X,p),net(X[:,[0,4,2,1,3]],p),atol=1e-12)
    print('PASS gradient directional error',float(maxerr),'peer permutation, parameters',
          sum(v.size for v in p.values()),flush=True)

def fit(X,y,seed):
    rng=np.random.default_rng(seed+10000)
    p=init(seed)
    m={k:np.zeros_like(v) for k,v in p.items()}
    v={k:np.zeros_like(w) for k,w in p.items()}
    step=0
    trace=[]
    for epoch,lr in enumerate([.003,.002,.001,.0005],1):
        order=rng.permutation(len(y))
        total=0.
        for start in range(0,len(order),512):
            ii=order[start:start+512]
            loss,grads=net(X[ii],p,y[ii])
            total+=float(loss)*len(ii)
            step+=1
            for key,g in grads.items():
                m[key]=.9*m[key]+.1*g
                v[key]=.999*v[key]+.001*g*g
                p[key]-=lr*(m[key]/(1-.9**step))/(np.sqrt(v[key]/(1-.999**step))+1e-8)
        trace.append(total/len(y))
    assert np.isfinite(trace).all()
    return p,trace

def infer(X,p):
    return np.concatenate([net(X[i:i+4096],p) for i in range(0,len(X),4096)])
