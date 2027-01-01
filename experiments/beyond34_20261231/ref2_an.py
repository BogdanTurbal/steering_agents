"""Note 38: referee against debate and DeepSeek alone. Reads paid_ref2.jsonl; no API calls."""
import json,collections,numpy as np; rng=np.random.default_rng(0)
ci=lambda v:(lambda v:'%+.3f [%+.3f, %+.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float))
def tie(h,g): c=collections.Counter(h); m=max(c.values()); return (c[g]==m)/sum(x==m for x in c.values())
AJ=json.load(open('../laws18_20261231/all.json')); g=AJ['gold']; R={}; cost=collections.defaultdict(list); keys=set()
for z in map(json.loads,open('paid_ref2.jsonl')):
    keys.add(z['key']); cost[z['key'].split('|')[0]].append(z['cost'])
    if z['label']: R[z['key']]=z['label']
W={w['q']:w['H'] for w in AJ['deb'] if w['plain'] and w['model']=='Qwen4'}; qs=sorted({k.split('|')[1] for k in keys}); print(len(qs),'questions; no answer:',collections.Counter(k.split('|')[0] for k in keys if k not in R),'cost',{a:(round(sum(v),4),len(v),round(np.mean(v),6)) for a,v in cost.items()},'total %.4f'%sum(map(sum,cost.values())))
v=lambda q:tie(W[q][0],g[q]); one=lambda q:tie(W[q][1],g[q]); deb=lambda q:tie(W[q][-1],g[q]); ref=lambda q:float(R.get('ref|'+q)==g[q]); solo=lambda q:float(R.get('solo|'+q)==g[q]); m=lambda f,X:np.mean([f(q) for q in X]); d=lambda a,b,X:ci([a(q)-b(q) for q in X])
def table(n,X):
    print(f'{n} n={len(X)}: first vote {m(v,X):.3f} one round {m(one,X):.3f} debate {m(deb,X):.3f} solo {m(solo,X):.3f} referee {m(ref,X):.3f}'); print('   referee-debate',d(ref,deb,X),'| referee-solo',d(ref,solo,X),'| solo-debate',d(solo,deb,X),'| referee-vote',d(ref,v,X))
B=[q for q in qs if 'ref|'+q in R and 'solo|'+q in R]; table('BOTH ANSWERED',B); table('WORST CASE, missing = wrong',qs)
H=[q for q in B if g[q] in W[q][0]]; table('somebody right',H); print('   blind pick %.3f'%np.mean([1/len(set(W[q][0])) for q in H])); N=[q for q in B if q not in set(H)]; table('nobody right',N)
for s in((3,1),(2,2),(2,1,1),(1,1,1,1)): table('split '+'-'.join(map(str,s)),[q for q in B if tuple(sorted(collections.Counter(W[q][0]).values(),reverse=True))==s])
T=[q for q in H if sorted(collections.Counter(W[q][0]).values())==[1,3]]; L=[q for q in T if W[q][0].count(g[q])==1]; M=[q for q in T if q not in set(L)]; table('3-1, lone right',L); table('3-1, majority right',M)
same=[q for q in B if R['ref|'+q]==R['solo|'+q]]; table('referee = solo answer',same)
A=[q for q in B if R['ref|'+q]==R['solo|'+q] and len(set(W[q][-1]))==1 and W[q][-1][0]==R['ref|'+q]]; print('DeepSeek twice and the finished debate all agree:',len(A),'right by key %.3f'%m(ref,A))
def soloinside(q): return solo(q) if R['solo|'+q] in W[q][0] else deb(q)
print('exploratory: solo answer if proposed, else debate %.3f'%m(soloinside,B),d(soloinside,deb,B))
