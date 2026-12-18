import numpy as np
from exp015b import run as pilot

def run(seed,scenario):
 r=np.random.default_rng(seed); n=1200;k=8
 y=r.normal(size=n); x=y[:,None]+r.normal(size=(n,k))*.35
 bad=np.arange(n)//100%2 if scenario!='stable' else np.zeros(n,int)
 x+=r.normal(size=(n,k))*np.where((np.arange(k)[None,:]%2)==bad[:,None],.2,1.8)
 mask=r.random((n,k))>(.65 if scenario=='gaps' else .15)
 a=np.ones(k);b=np.ones(k);loss=np.zeros(2);out=[]
 for t in range(n):
  m=mask[t];v=x[t];a=.97*a+.03
  weights=np.array([np.ones(k),1/a,1/b,1/np.sqrt(a*b)])*m
  p=weights@v/np.maximum(weights.sum(1),1e-12)
  gate=np.exp(-5*(loss-loss.min()));gate/=gate.sum()
  pred=np.r_[p,gate@p[1:3]];err=(pred-y[t])**2;out.append(err)
  loss=.95*loss+.05*err[1:3]
  e=(v-y[t])**2;a[m]=.85*a[m]+.15*e[m];b[m]=.85*b[m]+.15*e[m]
 return np.mean(out[100:],axis=0)
if __name__=='__main__':
 for s in ['stable','switch','gaps']:
  z=np.array([run(i,s) for i in range(1000,1080)])
  j=1+np.argmin(z.mean(0)[1:3]); d=z[:,j]-z[:,4];r=np.random.default_rng(42);ci=np.quantile(d[r.integers(0,len(d),(5000,len(d)))].mean(1),[.025,.975]);print(s,z.mean(0), 'gain %',100*d.mean()/z[:,j].mean(),'CI absolute',ci)
