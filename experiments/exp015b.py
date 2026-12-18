import numpy as np
# Independent synthetic pilot: estimate neighbor reliability from observed squared residuals.
def run(seed, scenario):
 r=np.random.default_rng(seed); n=1200; k=8
 y=r.normal(size=n); x=y[:,None]+r.normal(size=(n,k))*.35
 bad=np.arange(n)//100%2 if scenario!='stable' else np.zeros(n,int)
 x+=r.normal(size=(n,k))*np.where((np.arange(k)[None,:]%2)==bad[:,None],.2,1.8)
 mask=r.random((n,k))>(.65 if scenario=='gaps' else .15)
 a=np.ones(k); b=np.ones(k); out=np.zeros((n,4))
 for t in range(n):
  m=mask[t]; v=x[t]; a=.97*a+.03
  for j,w in enumerate([np.ones(k),1/a,1/b,1/np.sqrt(a*b)]):
   w=w*m; pred=np.dot(w,v)/max(w.sum(),1e-12); out[t,j]=(pred-y[t])**2
  # delayed target feedback, identical across methods
  e=(v-y[t])**2; a[m]=.85*a[m]+.15*e[m]; b[m]=.85*b[m]+.15*e[m]
 return out[100:].mean(0)
if __name__=='__main__':
 for s in ['stable','switch','gaps']:
  z=np.array([run(i,s) for i in range(40)]); print(s, np.round(z.mean(0),5), 'dual vs best single %',round(100*(1-z.mean(0)[3]/min(z.mean(0)[1:3])),2))
