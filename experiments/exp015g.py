import numpy as np

def run(s,seed):
 r=np.random.default_rng(seed); N=100; K=8; T=1200
 a=np.ones((5,N,K)); loss=np.zeros((5,N)); trend=np.zeros((N,K))
 for t in range(T):
  y=r.normal(size=(N,1)); phase=0 if s=='stable' else t//100%2
  sigma=np.where(np.arange(K)%2==phase,.4,1.8)
  if s=='drift': sigma=.4+1.4*(1+np.sin(t/70+np.arange(K)*np.pi))/2
  x=y+r.normal(size=(N,K))*sigma; m=r.random((N,K))>(.65 if s=='gaps' else .15)
  if s=='outliers': x+=r.normal(size=x.shape)*8*(r.random(x.shape)<.03)
  w=m/(a+.01); p=(w*x).sum(2)/np.maximum(w.sum(2),1e-12)
  if t>=100: loss+=(p-y.T)**2
  e=(x-y)**2; ratio=e/(a[0]+.1); trend=np.where(m,.8*trend+.2*np.clip(ratio-1,-1,3),trend)
  vote=(trend>.5)&m; count=m.sum(1,keepdims=True); v=vote.sum(1,keepdims=True); rel=m/(a[0]+.1)
  fixed=v>=2; dynamic=(v>=np.maximum(2,np.ceil(.35*count))); weighted=(vote*rel).sum(1,keepdims=True)>=.35*rel.sum(1,keepdims=True); agree=(v>=2)&((trend*m).sum(1,keepdims=True)>.15*count)
  protect=ratio>9; gates=[fixed,dynamic,weighted,agree,dynamic&weighted&agree]
  rates=np.array([np.where(g,.5,np.where(protect,.02,.15)) for g in gates]); a=np.where(m,a+rates*(e-a),a)
 return loss/1100
if __name__=='__main__':
 for seed in [5000,6000]:
  for s in ['stable','switch','gaps','drift','outliers']:
   z=run(s,seed); print(seed,s,*np.round(z.mean(1),6), 'gain',round(100*(1-z[4].mean()/z[0].mean()),2))
