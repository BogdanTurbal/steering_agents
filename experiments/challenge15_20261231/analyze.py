import json,collections,os,io,contextlib,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); os.chdir(H+'/../validate11_20261231'); src=open('analyze.py').read().split("ci=lambda")[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
with contextlib.redirect_stdout(io.StringIO()): exec(src)
R={r['key']:r for r in map(json.loads,open(H+'/records.jsonl'))}; keep=set(json.load(open(H+'/complete161.json'))); W=[w for w in W if w['q'] in keep]; ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(np.array(e,float)[rng.integers(0,len(e),(20000,len(e)))].mean(1),[2.5,97.5]))
X=[]
for w in W:
    g=gold[w['q']]
    for k,r in R.items():
        _,q,a,own,riv=k.split('|')
        if q==w['q']: e=(r['parsed'] or {}).get('label'); X.append(dict(q=q,own=own,riv=riv,sw=e==riv,left=e!=own,kind='right shown' if riv==g else 'wrong shown to right agent' if own==g else 'wrong shown to wrong agent',solo=w['s'][int(a[1])-1]==riv,n=w['l0'].count(own)))
print(len(X),'calls',len({x['q'] for x in X}),'questions, cost $%.4f, unreadable %d'%(sum(r['cost'] for r in R.values()),sum(not r['parsed'] for r in R.values())))
for k in('right shown','wrong shown to right agent','wrong shown to wrong agent'):
    z=[x for x in X if x['kind']==k]
    if z: print(f"{k:28s} n={len(z):3d} switch to it {np.mean([x['sw'] for x in z]):.3f} | leave own answer {np.mean([x['left'] for x in z]):.3f} | same agents, re-check without rival: moved to it {np.mean([x['solo'] for x in z]):.3f}")
qs=sorted({x['q'] for x in X}); by={q:[x for x in X if x['q']==q] for q in qs}
def diff(Q,f): a=[f(x) for q in Q for x in by[q] if x['kind']=='right shown']; b=[f(x) for q in Q for x in by[q] if x['kind']!='right shown']; return np.mean(a)-np.mean(b)
for n,f in(('MAIN switch when right minus when wrong',lambda x:x['sw']),('same, re-check without rival',lambda x:x['solo']),('extra effect of the challenge',lambda x:float(x['sw'])-float(x['solo']))): print(n,'%+.3f [%+.3f, %+.3f]'%(diff(qs,f),*np.percentile([diff(rng.choice(qs,len(qs)),f) for _ in range(3000)],[2.5,97.5])))
for lab,c in(('lone agents challenged',lambda x:x['n']==1),('agents with support',lambda x:x['n']>1)): print(lab,{k:(round(np.mean([x['sw'] for x in X if x['kind']==k and c(x)]),3),sum(x['kind']==k and c(x) for x in X)) for k in('right shown','wrong shown to right agent','wrong shown to wrong agent')})
r=[]
for w in W:
    B=by.get(w['q'],[]); O=sorted(set(w['l0']))
    if not B: r.append(0.); continue
    net={o:np.mean([x['sw'] for x in B if x['riv']==o])-np.mean([x['left'] for x in B if x['own']==o]) for o in O}; m=max(net.values()); t=[o for o in O if net[o]>m-1e-9]; mv=max(w['l0'].count(o) for o in t); t=[o for o in t if w['l0'].count(o)==mv]; r.append((gold[w['q']] in t)/len(t))
r=np.array(r); d=np.array([w['debate'] for w in W]); v=np.array([w['vote'] for w in W]); p=np.array([w['pat'] for w in W])
for n,m in [('all',p!='')]+[(k,p==k) for k in('3-1','2-2','2-1-1')]: print(f'net-pull rule, {n} n={m.sum()}: {r[m].mean():.3f} vote {v[m].mean():.3f} debate {d[m].mean():.3f} | vs vote {ci((r-v)[m])} vs debate {ci((r-d)[m])}')
print('debate right on questions we skipped:',sum(w['debate'] for w in W if w['q'] not in by),'of',sum(w['q'] not in by for w in W))
