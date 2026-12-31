"""Weighted re-check vote: weights fitted on the 237 old questions and frozen, then scored once on experiment 11."""
import json,sys,os,io,contextlib,numpy as np,feat
from scipy.optimize import minimize
K=6; S=json.load(open('search_items.json')); X,y,m,q=feat.B(S); X=X.reshape(-1,K,5); y=y.reshape(-1,K); m=m.reshape(-1,K); sd=X[m>0].std(0)
def f(b): s=np.where(m>0,X/sd@b,-1e9); mx=s.max(1,keepdims=True); return (np.log(np.exp(s-mx).sum(1))+mx[:,0]-(np.where(y>0,s,0)).sum(1)).mean()+.02*b@b
if not os.path.exists('frozen_vote.json'): json.dump(dict(zip(feat.NB,(minimize(f,np.zeros(5)).x/sd).round(3))),open('frozen_vote.json','w'))
w_=json.load(open('frozen_vote.json')); b=np.array([w_[k] for k in feat.NB]); print('frozen weights',w_)
if len(sys.argv)<2: sys.exit()
rng=np.random.default_rng(0); here=os.getcwd(); src=open('../validate11_20261231/analyze.py').read().split("ci=lambda")[0].replace('os.path.dirname(os.path.abspath(__file__))',repr(here+'/../validate11_20261231'))
with contextlib.redirect_stdout(io.StringIO()): exec(src)
os.chdir(here); V=[dict(q=w['q'],l0=w['l0'],s=w['s'],g=gold[w['q']]) for w in W]; X,y,m,q=feat.B(V,True); s=np.where(m.reshape(-1,6)>0,(X@b).reshape(-1,6),-1e9); t=s>=s.max(1,keepdims=True)-1e-9; a=(t*y.reshape(-1,6)).sum(1)/t.sum(1); D={w['q']:w for w in W}
d=np.array([D[z]['debate'] for z in q]); v=np.array([D[z]['vote'] for z in q]); rv=np.array([credit(D[z]['s'],gold[z]) for z in q]); pt=np.array([D[z]['pat'] for z in q]); has=np.array([gold[z] in set(D[z]['l0'])|set(D[z]['s']) for z in q])
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(e[rng.integers(0,len(e),(20000,len(e)))].mean(1),[2.5,97.5]))
for n,k in [('all new splits',pt!=''),('right answer available',has)]+[(p,pt==p) for p in sorted(set(pt),reverse=True)]: print(f'{n} n={k.sum()}: first vote {v[k].mean():.3f} | plain re-check vote {rv[k].mean():.3f} | weighted re-check vote {a[k].mean():.3f} | debate {d[k].mean():.3f} || weighted minus debate {ci((a-d)[k])} minus first vote {ci((a-v)[k])} | re-check minus debate {ci((rv-d)[k])}')
print('better/worse than debate:',int((a>d).sum()),int((a<d).sum())); N_=N; c=lambda t:sum(r['cost'] for k,r in N_.items() if t in k and k.split('#')[0] in D)/len(W); print('cost per split question: re-checks $%.5f, debate stopped at agreement $%.5f'%(c('rev:solo'),c('rev:debate')+c('orch:debate')))
