"""Seed-level paired inference. Intervals condition on training and scenario choices."""
import numpy as np,pandas as pd
from experiments import exp013 as old
from experiments.train014 import OUT

def analyse(out=OUT):
    allrows=pd.read_csv(out/'per_seed.csv')
    df=allrows[allrows.scenario.isin(old.SCENARIOS)]
    means=allrows.groupby(['scenario','config']).mean(numeric_only=True).drop(columns='seed')
    means.to_csv(out/'summary.csv')
    p=means.mse.unstack().loc[list(old.SCENARIOS)]
    r=p.div(p.raw,axis=0)
    s=means.loc['shared_to_individual']
    table=pd.DataFrame({'macro':r.mean(),'individual_raw':r.loc['individual'],
             'post_raw':s.post/s.loc['raw','post'],'post_full':s.post/s.loc['full','post'],
             'early_raw':s.shock16/s.loc['raw','shock16'],'late_raw':s.late/s.loc['raw','late'],
             'wins_A22':p.lt(p.A22,axis=0).sum()})
    table['both_safety']=(table.individual_raw<=1.05)&(table.post_raw<=1.05)
    table=table.sort_values('macro')
    table.to_csv(out/'scores.csv')
    print(table.round(5).to_string())
    i=pd.read_csv(out/'per_init.csv')
    pp=i[i.scenario.isin(old.SCENARIOS)].groupby(['scenario','config','init']).mse.mean().unstack([1,2])
    by_init=pp.div(p.raw,axis=0).mean().rename('macro')
    by_init.to_csv(out/'scores_init.csv')
    print(by_init)
    rng=np.random.default_rng(14014)
    n=6000; M=24; L=len(old.SCENARIOS)
    indices=rng.integers(M,size=(n,L,M))
    def draws(cfg):
        x=df[df.config==cfg].pivot(index='scenario',columns='seed',values='mse').loc[list(old.SCENARIOS)].to_numpy()
        return x[np.arange(L)[None,:,None],indices].mean(2)
    raw=draws('raw')
    macro={c:(draws(c)/raw).mean(1) for c in ('A22','transformer','hybrid','both','history','current','constant','verified','sleep','provenance','B2','full')}
    records=[]
    def record(contrast,estimate,samples,alpha=.05,unit='relative_pct',family='exploratory'):
        low,high=np.quantile(samples,[alpha/2,1-alpha/2])
        records.append(dict(contrast=contrast,family=family,unit=unit,estimate=estimate,low=low,high=high,coverage=1-alpha))
    for a,b in [('transformer','A22'),('both','A22'),('hybrid','transformer'),('verified','A22'),('both','provenance'),('both','sleep'),('B2','full'),('both','history'),('both','current')]:
        main=len(records)<3
        record(a+' vs '+b,100*(table.loc[a,'macro']/table.loc[b,'macro']-1),
               100*(macro[a]/macro[b]-1),.05/3 if main else .05,
               family='primary' if main else 'exploratory')
    def joint(a):
        return a['both']-a['history']-a['current']+a['constant']
    record('joint interaction',joint(table.macro),joint(macro),unit='macro_difference')
    for scenario,windows in [('return',['t160_start','t320_start','t320_next','t320_rest']),
                            ('shared_to_individual',['shock16','post','late']),
                            ('blind3',['post','late']),('biased',['mse']),('noise2',['mse']),('offset12',['mse'])]:
        for win in windows:
            vals=allrows[allrows.scenario==scenario].pivot(index='seed',columns='config',values=win)
            ix=rng.integers(M,size=(n,M))
            for a,b in [('both','A22'),('both','history'),('both','current'),('both','sleep'),
                        ('verified','both'),('verified','raw_verified'),('both','raw'),('A22','raw'),
                        ('hybrid','transformer'),('transformer','both')]:
                x=vals[a].to_numpy(); y=vals[b].to_numpy()
                record(f'{scenario} {win} {a} vs {b}',100*(x.mean()/y.mean()-1),100*(x[ix].mean(1)/y[ix].mean(1)-1))
    stats=pd.DataFrame(records)
    stats.to_csv(out/'contrasts.csv',index=False)
    print(stats.iloc[:10].round(5).to_string(index=False))
    print('PASS',len(df),'core +',len(allrows)-len(df),'probe rows. All methods, all seeds.')
if __name__=='__main__': analyse()
