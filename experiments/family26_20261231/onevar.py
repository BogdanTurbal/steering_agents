"""1.39 x firm supporters (one variable) against the current formula, same first-debate-round answers, held out by question. Qwen4."""
import sys,json; sys.path.insert(0,'../pull23_20261231'); from pm import *
A=json.load(open('../laws18_20261231/all.json')); G=A['gold']; W=[w for w in A['firm'] if w['h1'] and None not in w['h1']+w['l0']+w['s'] and len(set(w['l0']))>1]
F={w['q']:collections.Counter(a for a,b in zip(w['l0'],w['s']) if a==b) for w in W}
d=Data([dict(q=w['q'],H=[w['l0'],w['h1']]) for w in W],G); d.cov([lambda q,x:F[q][x]]); d.draws(1024,2)
Z=dict(k1=0,c1=0,tau=0); n=d.na.sum(); print(d.nq,'questions',int(n),'answers')
d1=-loglik(d,ten({**Z,'x0':1.39})).cpu().numpy(); E={'1.39 x firm supporters, as published':d1}; print('%-46s error %.3f'%('1.39 x firm supporters, as published',d1.sum()/n))
import pm
def run(name,free):
    old=dict(pm.P0); pm.P0.update({k:0. for k in Z if k not in free}); 
    try: p,se,e=cv(d,free)
    finally: pm.P0.update(old)
    E[name]=e; print('%-46s error %.3f | better than 1.39 by %s | %s'%(name,e.sum()/n,cmp(d,d1,e),p),flush=True)
run('one variable, refitted',['x0']); run('own answer + peers\' votes',['k1','c1']); run('votes + hidden pull',['k1','c1','sQ']); run('current formula: votes + pull + right answer',['k1','c1','sQ','tau'])
run('firm supporters + hidden pull',['x0','sQ']); run('votes + firm + pull',['k1','c1','x0','sQ']); run('votes + firm + pull + right answer',['k1','c1','x0','sQ','tau'])
print('firm+pull vs votes+pull',cmp(d,E['votes + hidden pull'],E['firm supporters + hidden pull'])); print('everything vs current',cmp(d,E['current formula: votes + pull + right answer'],E['votes + firm + pull + right answer']))
