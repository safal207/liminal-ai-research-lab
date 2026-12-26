"""Reconstruction of independently executed switcher procedure; not original script."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import exp015u as u
import exp015t as t
A=(.05,.1,.2,.4); H=(0,.02,.04,.08,.15,.3)
GRID=[(a,h) for a in A for h in H]
CAL=list(range(320000,320032)); TEST=list(range(321000,321064))
NAMES=['base','fast','half','council']+[f'a{a}_h{h}' for a,h in GRID]

def run(seeds,nets):
    out=[]; n=len(seeds)
    for lev in t.j.LEVELS:
        for mode in t.MODES:
            x,mask,y,steps=t.draw(seeds,mode,lev)
            pred,*_=u.replay(seeds,nets,x,mask,y)
            loss=(pred-y)**2
            base,fast=loss[:,:,0],loss[:,:,1]
            reward=(base-fast)/(base+fast+1e-12)
            rep=np.zeros(base.shape,bool)
            win=steps[:,1:,None]+np.arange(16)
            rep[win,np.arange(n)[:,None,None]]=True
            quiet=np.r_[100:400,800:1200]
            rows=[base,fast,loss[:,:,2],loss[:,:,9]]
            acts=[]
            for a,h in GRID:
                score=np.zeros(n); choice=np.zeros_like(base,dtype=bool)
                for i in range(len(base)):
                    choice[i]=score>h
                    score += a*(reward[i]-score)
                rows.append(np.where(choice,fast,base)); acts.append(choice)
            vals=np.stack(rows)
            full=vals[:,100:,:].sum(1)
            q=vals[:,quiet,:].sum(1)
            rr=(vals*rep[None,...]).sum(1)
            act=np.stack(acts)
            af=act[:,100:,:].sum(1)/1100
            aq=act[:,quiet,:].sum(1)/len(quiet)
            ar=(act*rep[None,...]).sum(1)/np.maximum(rep.sum(0),1)
            out.append({'mode':mode,'level':lev,'full':full.tolist(),'quiet':q.tolist(),'repeat':rr.tolist(),'active_full':af.tolist(),'active_quiet':aq.tolist(),'active_repeat':ar.tolist()})
    return out

def effects(out,idx):
    a={m:np.asarray([r[m] for r in out]) for m in ['full','quiet','repeat']}
    res={}
    for m,v in a.items():
        use=v[:,0,:].sum(1)>0
        res[m]=(100*(v[use,idx,:].sum(1)/v[use,0,:].sum(1)-1)).tolist()
    return res

def summary(e):
    return {k:float(np.mean(v)) for k,v in e.items()}

def main():
    nets=u.load();cal=run(CAL,nets)
    cand=[]
    for idx,(alpha,theta) in enumerate(GRID,4):
        e=effects(cal,idx);cand.append({'idx':idx,'alpha':alpha,'theta':theta,**summary(e),'worst_quiet':max(e['quiet'])})
    feasible=[v for v in cand if v['worst_quiet']<=1.]
    selected=min(feasible,key=lambda v:v['full']) if feasible else {'idx':0,'alpha':None,'theta':None}
    # Holdout only after the calibration decision; no tuning afterwards.
    test=run(TEST,nets)
    indices=[0,1,2,3,selected['idx'],min(cand,key=lambda v:v['full'])['idx']]
    stats={NAMES[i]:{**summary(effects(test,i)),'worst_quiet':max(effects(test,i)['quiet']),'quiet_violations':sum(x>1. for x in effects(test,i)['quiet']),'full_violations':sum(x>1. for x in effects(test,i)['full'])} for i in indices}
    pairs=np.random.default_rng(20261226).integers(0,len(TEST),size=(2000,len(TEST)))
    bci={}
    for m in ['full','quiet','repeat']:
        vals=np.asarray([r[m] for r in test]);use=vals[:,0,:].sum(1)>0;val=vals[use]
        draws=np.array([(100*(val[:,selected['idx'],p].sum(1)/val[:,0,p].sum(1)-1)).mean() for p in pairs]); bci[m]=np.percentile(draws,[2.5,97.5]).tolist()
    print(json.dumps({'calibration_seeds':CAL,'holdout_seeds':TEST,'candidate_names':NAMES,'selection':selected,'calibration':cand,'holdout_summary':stats,'selected_bootstrap_ci':bci,'holdout_per_seed':test},indent=2))
if __name__=='__main__':main()
