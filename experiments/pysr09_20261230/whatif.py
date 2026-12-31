"""Screening demo: predicted panel accuracy of protocol changes on all 286 saved 3-1 splits, firmness formula, 5 rounds, switchers count as firm."""
import os
src=open('simulate.py').read().split("def fitv6")[0]; exec(src)
P=o31+W
for w in P: w['g']=gold[w['q']]
def sim(w,rule='all',mult=1.0,weak=0.0,rounds=5,NS=6000):
    O=sorted(set(w['l0'])); k=len(O); idx=np.array([O.index(x) for x in w['l0']]); S=np.tile(idx,(NS,1)); F=np.tile([float(w['s'][i]==w['l0'][i]) for i in range(4)],(NS,1)); wrong=np.array([x!=w['g'] for x in w['l0']])
    if weak: F=F*(1-(rng.random(F.shape)<weak)*wrong)
    V=np.ones((NS,4)); V[:,w['l0'].index([x for x in O if w['l0'].count(x)==1][0])]=mult
    for t in range(rounds):
        H1=(S[:,:,None]==np.arange(k)).astype(float); B=H1*(F*(V if t==0 else 1))[:,:,None]; own=H1*F[:,:,None]
        if rule=='all': u=np.repeat(B.sum(1)[:,None,:],4,1)
        elif rule=='one': # each agent sees one random peer
            j=(np.arange(4)+rng.integers(1,4,(NS,4)))%4; u=own+np.take_along_axis(B,j[:,:,None].repeat(k,2),1)
        elif rule=='distinct': u=own+np.stack([np.delete(B,i,1).max(1) for i in range(4)],1)   # each answer shown once, not how many hold it
        N=(1.39*u+rng.gumbel(size=u.shape)).argmax(2); F=np.where(N!=S,1,F); S=N
    c=(S[:,:,None]==np.arange(k)).sum(1); top=c==c.max(1,keepdims=True); p=(top/top.sum(1,keepdims=True)).mean(0); return p[O.index(w['g'])] if w['g'] in O else 0.
run=lambda **k:np.array([sim(w,**k) for w in P]); b=run(); print('n',len(P),'vote %.3f real debate %.3f ceiling (right answer proposed) %.3f'%(np.mean([w['vote'] if 'vote' in w else w['a']==w['g'] for w in P]),np.mean([w['debate'] for w in P]),np.mean([w['g'] in w['l0'] for w in P])))
print('baseline debate %.3f'%b.mean()); b2=run(); print('simulation noise: rerun differs by %+.4f'%(b2-b).mean())
for nm,k in (('each answer shown once, counts hidden',dict(rule='distinct')),('each agent sees one random peer',dict(rule='one')),('lone answer counts double in round 1',dict(mult=2)),('lone answer counts triple in round 1',dict(mult=3)),('1 round',dict(rounds=1)),('25% of firm wrong agents made to waver',dict(weak=.25)),('50% of firm wrong agents made to waver',dict(weak=.5)),('75% of firm wrong agents made to waver',dict(weak=.75))):
    x=run(**k); print('%-42s %.3f  vs baseline %s'%(nm,x.mean(),ci(x-b)))
