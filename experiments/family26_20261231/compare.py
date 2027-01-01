"""Mistakes shared between model families, and does mixing help? usage: compare.py TAG[,TAG]"""
import sys,os; exec(open('qwen.py').read().split("if __name__")[0]); from itertools import combinations
S={'Qwen3.8':S3,'Qwen4':S4}
for t in (sys.argv[1].split(',') if len(sys.argv)>1 else []):
    d=collections.defaultdict(list); bad=0
    for l in open(t+'.jsonl'):
        r=json.loads(l); x=(r['parsed'] or {}).get('label'); bad+=x is None
        if x in list('ABCDEFGHIJ'): d[r['key'].split('|')[1]].append(x)
    S[t]=d; print(t,sum(map(len,d.values())),'answers,',bad,'without an answer')
Q=[q for q in Q if all(len(S[m][q])>=(4 if 'Qwen' in m else 1) for m in S)]; n=min(4,min(len(S[m][q]) for m in S for q in Q)); print(len(Q),'questions; votes per model up to',n); O='ABCDEFGHIJ'
P={m:np.array([[S[m][q].count(o)/len(S[m][q]) for o in O] for q in Q]) for m in S}; g=np.array([O.index(G[q]) for q in Q]); I=np.arange(len(Q)); boot=rng.integers(0,len(Q),(4000,len(Q))); f=lambda v:'%.3f [%.3f, %.3f]'%(v.mean(),*np.percentile(v[boot].mean(1),[2.5,97.5]))
print('\nright, single answer:'); [print(f'  {m:10s} {f(P[m][I,g])}') for m in S]
print('\ntwo single answers, one from each: when both are wrong, how often the same wrong answer')
def both(a,b):
    if a==b:
        k=np.array([len(S[a][q]) for q in Q]); w=k>1
        if w.sum()<20: return None
        c=P[a]*k[:,None]; J=c*(c-1)/np.maximum(k*(k-1),1)[:,None]; r=c[I,g]; W=(k-r)*(k-r-1)/np.maximum(k*(k-1),1); s=J.sum(1)-J[I,g]; return s*w,W*w
    A,B_=P[a].copy(),P[b].copy(); W=(1-A[I,g])*(1-B_[I,g]); A[I,g]=0; return (A*B_).sum(1),W
for a in S:
    for b in list(S)[list(S).index(a):]:
        r=both(a,b)
        if r: s,W=r; z=s[boot].sum(1)/W[boot].sum(1); print(f'  {a:10s} {b:10s} {s.sum()/W.sum():.3f} [{np.percentile(z,2.5):.3f}, {np.percentile(z,97.5):.3f}]')
def vote(mix,rep=300):
    o=np.zeros(len(Q))
    for i,q in enumerate(Q):
        for _ in range(rep): c=collections.Counter(x for m,k in mix.items() for x in (S[m][q][j] for j in rng.permutation(len(S[m][q]))[:k])); m_=max(c.values()); o[i]+=(c[G[q]]==m_)/sum(v==m_ for v in c.values())
    return o/rep
print('\nmajority vote of 4:'); base=vote({'Qwen4':4}); print('  4 x Qwen4',f(base)); print('  2 x Qwen4 + 2 x Qwen3.8',f(v:=vote({'Qwen4':2,'Qwen3.8':2})),'against 4 x Qwen4',ci(v-base) if 'ci' in dir() else '')
ci=lambda d:'%+.3f [%+.3f, %+.3f]'%(d.mean(),*np.percentile(d[boot].mean(1),[2.5,97.5]))
for m in [x for x in S if 'Qwen' not in x]:
    if n>=4: print(f'  4 x {m}',f(vote({m:4})))
    k=min(2,n); v=vote({'Qwen4':4-k,m:k}); print(f'  {4-k} x Qwen4 + {k} x {m}',f(v),'against 4 x Qwen4',ci(v-base)); v=vote({'Qwen4':4,m:min(4,n)}); print(f'  4 x Qwen4 + {min(4,n)} x {m}',f(v),'against 4 x Qwen4',ci(v-base))
top={m:P[m].argmax(1) for m in S}; al=np.all([top[m]==top['Qwen4'] for m in S],0); w=al&(top['Qwen4']!=g); print(f'\nall models have the same top answer on {al.sum()} questions; right in {np.mean(top["Qwen4"][al]==g[al]):.2f}; all agree on the same wrong answer: {w.sum()} questions'); json.dump([dict(q=Q[i],key=O[g[i]],models=O[top['Qwen4'][i]],share={m:round(P[m][i,top['Qwen4'][i]],2) for m in S}) for i in np.where(w)[0]],open('same_wrong.json','w'),indent=0)
