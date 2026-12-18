import numpy as np

def run(s,seed):
 r=np.random.default_rng(seed); N=100; K=8; T=1200
 a=np.ones((4,N,K)); trend=np.zeros((N,K)); loss=np.zeros((4,N))
 for t in range(T):
  y=r.normal(size=(N,1)); phase=0 if s=='stable' else t//100%2
  sigma=np.where(np.arange(K)%2==phase,.4,1.8)
  if s=='drift': sigma=.4+1.4*(1+np.sin(t/70+np.arange(K)*np.pi))/2
  x=y+r.normal(size=(N,K))*sigma; m=r.random((N,K))>(.65 if s=='gaps' else .15)
  if s=='outliers': x+=r.normal(size=x.shape)*8*(r.random(x.shape)<.03)
  w=m/(a+.01); p=(w*x).sum(2)/np.maximum(w.sum(2),1e-12)
  if t>=100: loss+=(p-y.T)**2
  e=(x-y)**2; ratio=e/(a[3]+.1); trend=np.where(m,.8*trend+.2*np.clip(ratio-1,-1,3),trend)
  rate=.15+.35*(trend>.5); protect=ratio>9
  rates=np.array([np.full_like(e,.15),rate,np.where(protect,.02,.15),np.where(protect,.02,rate)])
  a=np.where(m,a+rates*(e-a),a)
 return loss/1100
if __name__=='__main__':
 for s in ['stable','switch','gaps','drift','outliers']:
  z=run(s,3000); print(s, np.round(z.mean(1),6), np.round(100*(1-z.mean(1)/z.mean(1)[0]),2))
