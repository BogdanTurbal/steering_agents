import os
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'versus.py')).read().split("G=lambda")[0]; exec(src)
E_='../'; ld=lambda p:{r['key']:r for r in map(json.loads,open(p))}
RS={'first':(ld(E_+'split155_20261230/debate.jsonl'),ld(E_+'split155_20261230/solo.jsonl')),'fresh':(ld(E_+'confirm31_20261230/records.jsonl'),)*2,'new':(N,N)}
for w in D:
    B,Z=RS[w['ds']]; q=w['q']; w['cre']=sum(Z[f'{q}#t0|2|rev:solo|a{i}']['cost'] for i in range(1,5)); c=[]; un=False
    for t in range(2,7):
        k=[f'{q}#t0|{t}|rev:debate|a{i}' for i in range(1,5)]
        if any(x not in B for x in k): break
        c.append(sum(B[x]['cost'] for x in k)); l=[(B[x]['parsed'] or {}).get('label') for x in k]
        if len(set(l))==1 and l[0]: un=True; break
    if not un and f'{q}#t0|6|orch:debate|orchestrator' in B: c[-1]+=B[f'{q}#t0|6|orch:debate|orchestrator']['cost']
    w['c1']=c[0]; w['cd']=sum(c); w['nr']=len(c); w['cr']=w['cre']+w['c1']; w['un1']=len(set(w['h1']))==1
M=lambda S_,k:1e5*np.mean([w[k] for w in S_])   # thousandths of a cent
print('cost per split question in 1/1000 cent'); 
for n,f in [('all',lambda w:True)]+[(f'debate took {a}',lambda w,a=a:w['nr']==a) for a in(1,2,3,4,5)]+[('debate took 2+',lambda w:w['nr']>=2),('debate took 3+',lambda w:w['nr']>=3)]+[(p,lambda w,p=p:w['pat']==p) for p in('3-1','2-2','2-1-1')]+[(d,lambda w,d=d:w['ds']==d) for d in ds]:
    S_=[w for w in D if f(w)]
    if S_: rr=np.array([w['r'] for w in S_]); dd=np.array([w['debate'] for w in S_]); x=1e5*np.array([w['cr']-w['cd'] for w in S_]); print(f'  {n:18s} n={len(S_):3d} | rule {M(S_,"cr"):.0f} (re-check {M(S_,"cre"):.0f} + round 1 {M(S_,"c1"):.0f}) debate {M(S_,"cd"):.0f} | rule-debate cost {ci(x)} | right: rule {rr.mean():.3f} debate {dd.mean():.3f} diff {ci(rr-dd)}')
# cheaper variants
def headexp(w):   # expected votes from head counts only (V6-style, frozen, no re-check needed)
    e=collections.Counter()
    for i in range(4):
        p=soft(np.array([1.32*(w['l0'][i]==o)+(0,1.1,2.29,3.5)[sum(w['l0'][j]==o for j in range(4) if j!=i)] for o in w['O']]))
        for o,x in zip(w['O'],p): e[o]+=x
    return e
for w in D:
    e=headexp(w)
    for o in w['O']: w['f'][o]['s']=w['f'][o]['H']-e[o]
use=lambda w:w['g'] in w['O']
def fitacc(ks): L,P=lodo(rt(ks),len(ks)); return acc(ks,P)
Ts=fitacc('Ts'); V={'full rule':(lambda w:w['r'],lambda w:w['cr']),'one round, then vote':(lambda w:credit(w['h1'],w['g']),lambda w:w['c1']),'surprise from head counts (no re-check)':(lambda w:Ts[w['q']],lambda w:w['c1']),
 'one round; if not unanimous, full rule':(lambda w:credit(w['h1'],w['g']) if w['un1'] else w['r'],lambda w:w['c1']+(0 if w['un1'] else w['cre'])),'debate, stop at agreement':(lambda w:w['debate'],lambda w:w['cd']),'debate, at most 2 rounds*':(None,None)}
print('unanimous after round 1: %.2f'%np.mean([w['un1'] for w in D])); db=np.array([w['debate'] for w in D])
for n,(f,c) in V.items():
    if f is None: continue
    a=np.array([f(w) for w in D]); print(f'  {n:42s} right {a.mean():.3f} vs debate {ci(a-db)} | cost {1e5*np.mean([c(w) for w in D]):.0f} ({100*np.mean([c(w) for w in D])/np.mean([w["cd"] for w in D]):.0f}% of debate)')
a=np.array([w['cd'] for w in D]); o=np.sort(a)[::-1]; print('debate cost: top 10%% of questions = %.0f%% of cost'%(100*o[:len(o)//10].sum()/o.sum()))
L,P=lodo(rt('Ts'),2); print('T+s weights',{d:P[d].round(2).tolist() for d in ds}); a=np.array([Ts[w['q']] for w in D]); v=np.array([w['v'] for w in D]); h=np.array([w['h'] for w in D]); print('vs first vote',ci(a-v),'| vs one-round vote',ci(a-h),'| by set',{d:(round(a[[w['ds']==d for w in D]].mean(),3),round(db[[w['ds']==d for w in D]].mean(),3)) for d in ds})
