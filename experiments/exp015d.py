import numpy as np
# Factorial ablation: input disagreement detector x per-link plasticity.
def run(s):
 r=np.random.default_rng(2000); N=100; K=8; T=1200
 a=np.ones((4,N,K)); fast=np.ones((N,K)); slow=fast.copy(); loss=np.zeros((4,N))
 for t in range(T):
  y=r.normal(size=(N,1)); phase=0 if s=='stable' else t//100%2
  sigma=np.where(np.arange(K)%2==phase,.4,1.8)
  if s=='drift': sigma=.4+1.4*(1+np.sin(t/70+np.arange(K)*np.pi))/2
  x=y+r.normal(size=(N,K))*sigma; m=r.random((N,K))>(.65 if s=='gaps' else .15)
  if s=='outliers': x+=r.normal(size=x.shape)*8*(r.random(x.shape)<.03)
  center=(x*m).sum(1,keepdims=True)/np.maximum(m.sum(1,keepdims=True),1)
  d=(x-center)**2; fast=np.where(m,.8*fast+.2*d,fast);slow=np.where(m,.98*slow+.02*d,slow)
  change=np.clip(np.abs(np.log((fast+.1)/(slow+.1))),0,2)/2
  w=m/(a+.01); p=(w*x).sum(2)/np.maximum(w.sum(2),1e-12)
  if t>=100: loss+=(p-y.T)**2
  e=(x-y)**2
  rates=np.array([np.full_like(e,.15),np.broadcast_to(.15+.45*change.mean(1,keepdims=True),e.shape),.15+.45*np.clip(np.abs(e-a[2])/(a[2]+.1)/5,0,1),.15+.45*change])
  a=np.where(m,a+rates*(e-a),a)
 return loss/1100
if __name__=='__main__':
 for s in ['stable','switch','gaps','drift','outliers']:
  z=run(s); d=z[0]-z[3];r=np.random.default_rng(42);ci=np.quantile(d[r.integers(0,100,(5000,100))].mean(1),[.025,.975]);print(s,np.round(z.mean(1),6),round(100*d.mean()/z[0].mean(),2),ci)
