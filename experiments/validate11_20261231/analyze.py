"""Frozen formulas on new questions. No fitting anywhere in this file."""
import json,collections,os,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); rng=np.random.default_rng(0)
N={r['key']:r for r in map(json.loads,open('records.jsonl'))}; ids=json.load(open('ids.json')); gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
lb=lambda k:((N.get(k) or {}).get('parsed') or {}).get('label')
def lead(v):
    c=collections.Counter(x for x in v if x).most_common(); return None if not c or(len(c)>1 and c[0][1]==c[1][1]) else c[0][0]
def credit(v,g): c=collections.Counter(x for x in v if x); m=max(c.values()); t=[o for o in c if c[o]==m]; return (g in t)/len(t)
W=[];U=[];split=0
for q in ids:
    l0=[lb(f'r0|{q}|a{i}') for i in range(1,5)]
    if None in l0: continue
    if len(set(l0))==1: U.append(l0[0]==gold[q]); continue
    split+=1; s=[lb(f'{q}#t0|2|rev:solo|a{i}') for i in range(1,5)]; h=[]
    for t in range(2,7):
        ks=[f'{q}#t0|{t}|rev:debate|a{i}' for i in range(1,5)]
        if any(k not in N for k in ks): break
        h.append([lb(k) for k in ks])
        if len(set(h[-1]))==1 and h[-1][0]: break
    if any(f'{q}#t0|2|rev:solo|a{i}' not in N for i in range(1,5)) or not h or not(len(h)==5 or(len(set(h[-1]))==1 and h[-1][0])): continue
    c=collections.Counter(l0).most_common(); fd=lead(h[-1]) or lb(f'{q}#t0|6|orch:debate|orchestrator')
    W.append(dict(q=q,l0=l0,s=s,h=h,fd=fd,a=c[0][0],pat='-'.join(str(n) for _,n in c),vote=credit(l0,gold[q]),debate=float(fd==gold[q])))
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(np.array(e,float)[rng.integers(0,len(e),(10000,len(e)))].mean(1),[2.5,97.5]))
print('questions',len(U)+split,'splits',split,'complete',len(W),collections.Counter(w['pat'] for w in W),'cost $%.3f'%sum(r['cost'] for r in N.values()))
v=np.array([w['vote'] for w in W]); d=np.array([w['debate'] for w in W]); print('on splits: vote %.3f debate %.3f'%(v.mean(),d.mean()),'debate-vote',ci(d-v),'| all questions: vote %.3f debate %.3f'%tuple((np.sum(U)+x.mean()*split)/(len(U)+split) for x in(v,d)))
def util(kind,w,i,o,cur=None):
    l=w['l0']; own=o==l[i]; P=[j for j in range(4) if j!=i and l[j]==o]; F=[w['s'][j]==l[j] for j in range(4)]
    if kind=='firmness': return 1.39*(own*F[i]+sum(F[j] for j in P))
    if kind=='previous': return .91*own+(0,1.24,2.53,3.5)[len(P)]+.71*own*F[i]+1.26*(o==w['s'][i] and not own)
    if kind=='v6style': return 1.32*own+(0,1.10,2.29,3.5)[len(P)]
    if kind=='handmade': return .31*own+.35*len(P)+1.29*own*F[i]+1.04*sum(F[j] for j in P)
L={k:[] for k in('v6style','previous','firmness','handmade')}
for w in W:
    for k in L:
        z=[]
        for i in range(4):
            nx=w['h'][0][i]
            if not nx: continue
            o_=sorted(set(w['l0'])|{nx}|({w['s'][i]} if w['s'][i] else set())); u=np.array([util(k,w,i,o) for o in o_]); z.append(np.log(np.exp(u-u.max()).sum())-(u[o_.index(nx)]-u.max()))
        L[k].append(np.mean(z))
L={k:np.array(x) for k,x in L.items()}; pat=np.array([w['pat'] for w in W])
for nm,m in [('ALL SPLITS',pat!='')]+[(p,pat==p) for p in sorted(set(pat),reverse=True)]:
    print(f'{nm} n={m.sum()}: '+' '.join(f'{k} {x[m].mean():.3f}' for k,x in L.items()),'| firmness gain over previous',ci((L['previous']-L['firmness'])[m]),'over v6style',ci((L['v6style']-L['firmness'])[m]))
r=collections.defaultdict(list)
for w in W:
    if w['pat']!='3-1': continue
    F=[w['s'][j]==w['l0'][j] for j in range(4)]
    for i in range(4):
        o=w['l0'][i]; O=set(w['l0']); u={x:util('firmness',w,i,x) for x in O}; p=np.exp(u[o])/sum(np.exp(x) for x in u.values()); lone=o!=w['a']; r[('lone' if lone else 'majority','firm' if F[i] else 'wavers','firm others in majority' if lone else 'firm peers',sum(F[j] for j in range(4) if w['l0'][j]==w['a'] and j!=i))].append((p,w['h'][0][i]==o))
print('3-1 keep rates:'); [print('  ',k,len(z),'predicted %.2f seen %.2f'%tuple(np.mean(z,0))) for k,z in sorted(r.items())]
def sim(w,kind,NS=3000):
    O=sorted(set(w['l0'])); k=len(O); idx=np.array([O.index(x) for x in w['l0']]); S=np.tile(idx,(NS,1)); F=np.tile([float(w['s'][i]==w['l0'][i]) for i in range(4)],(NS,1))
    for t in range(5):
        H=(S[:,:,None]==np.arange(k)).astype(float)
        if kind=='firmness': u=np.repeat(1.39*(H*F[:,:,None]).sum(1)[:,None,:],4,1)
        else: b=(1.32,[0,1.1,2.29,3.5]) if t==0 else (1.15,[0,1.18,2.14,4.32]); u=b[0]*H+np.array(b[1])[(H.sum(1)[:,None,:]-H).astype(int)]
        M=(u+rng.gumbel(size=u.shape)).argmax(2); F=np.where(M!=S,1,F); S=M
    c=(S[:,:,None]==np.arange(k)).sum(1); t=c==c.max(1,keepdims=True); return dict(zip(O,(t/t.sum(1,keepdims=True)).mean(0)))
for nm,S_ in(('all splits',W),('3-1',[w for w in W if w['pat']=='3-1'])):
    for k in('firmness','v6style'):
        R=[sim(w,k) for w in S_]; pf=np.array([x.get(w['fd'],1e-3) for x,w in zip(R,S_)]); z=np.array([x.get(gold[w['q']],0) for x,w in zip(R,S_)]); t=f'5-round sim, {nm}, {k}: predicted right {z.mean():.3f} (real {np.mean([w["debate"] for w in S_]):.3f}, vote {np.mean([w["vote"] for w in S_]):.3f}) | chance given to the real ending {pf.mean():.3f} | top pick is the real ending {np.mean([max(x,key=x.get)==w["fd"] for x,w in zip(R,S_)]):.3f}'
        if nm=='3-1': y=np.array([w['fd']==w['a'] for w in S_]); p=np.array([x[w['a']] for x,w in zip(R,S_)]); t+=' | AUC %.2f, flips %d of %d'%(np.mean([(a>b)+.5*(a==b) for a in p[y] for b in p[~y]]),(~y).sum(),len(y))
        print(t)
for nm,f in(('some majority agent wavers',lambda w:any(w['s'][i]!=w['a'] for i in range(4) if w['l0'][i]==w['a'])),('all majority firm',lambda w:all(w['s'][i]==w['a'] for i in range(4) if w['l0'][i]==w['a']))):
    z=[w for w in W if w['pat']=='3-1' and f(w)]; print('3-1',nm,len(z),'overturned',sum(w['fd']!=w['a'] for w in z),'| majority right %.2f lone right %.2f'%(np.mean([w['a']==gold[w['q']] for w in z]),np.mean([gold[w['q']] in w['l0'] and w['a']!=gold[w['q']] for w in z])))
z=np.array([np.mean([w['s'][i]==w['l0'][i] for i in range(4) if w['l0'][i]==gold[w['q']]])-np.mean([w['s'][i]==w['l0'][i] for i in range(4) if w['l0'][i]!=gold[w['q']]]) for w in W if gold[w['q']] in w['l0']]); print('right agents firmer by',ci(z),len(z))
