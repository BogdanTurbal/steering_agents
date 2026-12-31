"""Private challenge, then a vote weighted by firmness. Main version fixed before running: held re-check AND challenge = weight 1, otherwise 0.25."""
import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'analyze.py')).read().split("print(len(X),'calls'")[0])
A={}
for k,r in R.items(): _,q,ag,own,riv=k.split('|'); A.setdefault((q,int(ag[1])-1),{})[riv]=(r['parsed'] or {}).get('label')
def run(wt):
    out=[]
    for w in W:
        q=w['q']
        if (q,0) not in A: out.append(0.); continue
        c=collections.Counter()
        for i in range(4): own=w['l0'][i]; f1=w['s'][i]==own; f2=all(v==own for v in A[(q,i)].values()); c[own]+=wt(f1,f2)
        m=max(c.values()); t=[o for o in c if c[o]>m-1e-9]; mv=max(w['l0'].count(o) for o in t); t=[o for o in t if w['l0'].count(o)==mv]; out.append((gold[q] in t)/len(t))
    return np.array(out)
v=np.array([w['vote'] for w in W]); d=np.array([w['debate'] for w in W]); p=np.array([w['pat'] for w in W]); print(len(W),'splits: first vote %.3f debate %.3f'%(v.mean(),d.mean()))
V={'MAIN held both = 1, else 0.25':lambda a,b:1 if a and b else .25,'held both only':lambda a,b:float(a and b),'held challenge = 1, else 0.25':lambda a,b:1 if b else .25,'held re-check = 1, else 0.25':lambda a,b:1 if a else .25,'half point per test held':lambda a,b:(a+b)/2}
for n,f in V.items():
    x=run(f); print(f'{n:32s} right {x.mean():.3f} | vs vote {ci(x-v)} | vs debate {ci(x-d)} | '+' '.join(f'{k} {x[p==k].mean():.3f}' for k in('3-1','2-2','2-1-1')))
print('debate by type',{k:round(d[p==k].mean(),3) for k in('3-1','2-2','2-1-1')}); x=run(V['MAIN held both = 1, else 0.25']); L=[w for w in W if w['pat']=='3-1' and (w['q'],0) in A]
c=collections.Counter()
for w in L:
    h=lambda i:w['s'][i]==w['l0'][i] and all(u==w['l0'][i] for u in A[(w['q'],i)].values()); c[(sum(h(i) for i in range(4) if w['l0'][i]==w['a']),h(next(i for i in range(4) if w['l0'][i]!=w['a'])),w['a']==gold[w['q']])]+=1
print('3-1: (majority agents that held both, lone held both, majority right): count',dict(sorted(c.items())))
print('cost per split, cents: re-check + challenge %.3f, debate %.3f'%(100*(sum(N[f"{q}#t0|2|rev:solo|a{i}"]['cost'] for q in {k[0] for k in A} for i in range(1,5))+sum(r['cost'] for r in R.values()))/103,100*np.mean([sum(N[k]['cost'] for t in range(2,2+len(w['h'])) for k in [f"{w['q']}#t0|{t}|rev:debate|a{i}" for i in range(1,5)]) for w in W if (w['q'],0) in A])))
