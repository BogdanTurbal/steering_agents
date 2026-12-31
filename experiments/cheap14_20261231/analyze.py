"""Frozen cheap rule on new questions. No fitting."""
import json,collections,os,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); rng=np.random.default_rng(0); N={r['key']:r for r in map(json.loads,open('records.jsonl'))}; ids=json.load(open('ids.json')); gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
lb=lambda k:((N.get(k) or {}).get('parsed') or {}).get('label'); C=lambda v:collections.Counter(x for x in v if x)
def credit(v,g): c=C(v); m=max(c.values()); t=[o for o in c if c[o]==m]; return (g in t)/len(t)
def rule(l0,h1):
    O=sorted(set(l0)|{x for x in h1 if x}); e=np.zeros(len(O))
    for i in range(4): u=np.array([1.32*(l0[i]==o)+(0,1.1,2.29,3.5)[sum(l0[j]==o for j in range(4) if j!=i)] for o in O]); p=np.exp(u-u.max()); e+=p/p.sum()
    s=np.array([.1*l0.count(o)+.3*h1.count(o) for o in O])-.3*e; return O,s
W=[];U=[];sp=0
for q in ids:
    l0=[lb(f'r0|{q}|a{i}') for i in range(1,5)]
    if None in l0: continue
    if len(set(l0))==1: U.append(l0[0]==gold[q]); continue
    sp+=1; h=[];c=[]
    for t in range(2,7):
        ks=[f'{q}#t0|{t}|rev:debate|a{i}' for i in range(1,5)]
        if any(k not in N for k in ks): break
        h.append([lb(k) for k in ks]); c.append(sum(N[k]['cost'] for k in ks))
        if len(set(h[-1]))==1 and h[-1][0]: break
    if not h or not(len(h)==5 or(len(set(h[-1]))==1 and h[-1][0])): continue
    m=C(h[-1]).most_common(); fd=m[0][0] if len(m)==1 or m[0][1]>m[1][1] else lb(f'{q}#t0|6|orch:debate|orchestrator'); o_=N.get(f'{q}#t0|6|orch:debate|orchestrator'); g=gold[q]; O,s=rule(l0,h[0]); t=s>=s.max()-1e-9
    W.append(dict(q=q,pat='-'.join(str(n) for _,n in C(l0).most_common()),v=credit(l0,g),h=credit(h[0],g),r=float((t*np.array([o==g for o in O])).sum()/t.sum()),d=float(fd==g),nr=len(h),c1=c[0],cd=sum(c)+(o_['cost'] if o_ else 0)))
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(np.array(e,float)[rng.integers(0,len(e),(20000,len(e)))].mean(1),[2.5,97.5])); G=lambda S,k:np.array([w[k] for w in S],float)
print('questions',len(U)+sp,'splits',sp,'complete',len(W),collections.Counter(w['pat'] for w in W),'total cost $%.3f'%sum(r['cost'] for r in N.values()))
for n,S in [('ALL',W)]+[(p,[w for w in W if w['pat']==p]) for p in('3-1','2-2','2-1-1')]+[('debate 2+ rounds',[w for w in W if w['nr']>1])]:
    r,v,h,d=(G(S,k) for k in 'rvhd'); print(f'{n} n={len(S)}: first vote {v.mean():.3f} one-round vote {h.mean():.3f} RULE {r.mean():.3f} debate {d.mean():.3f} | rule-vote {ci(r-v)} | rule-debate {ci(r-d)} | rule-one round {ci(r-h)} | debate-vote {ci(d-v)} | cost rule/debate {G(S,"c1").mean()/G(S,"cd").mean():.2f} (cents {100*G(S,"c1").mean():.3f} vs {100*G(S,"cd").mean():.3f})')
r,d=G(W,'r'),G(W,'d'); print('only rule right',(r>d).sum(),'only debate right',(r<d).sum(),'| all questions:',{k:round((sum(U)+G(W,k).mean()*sp)/(len(U)+sp),3) for k in 'vhrd'})
