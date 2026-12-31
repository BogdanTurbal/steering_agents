import os
HERE=os.path.dirname(os.path.abspath(__file__)); s=open(HERE+'/structures.py').read(); a=s.index('# ---------- A:'); b=s.index('# ---------- B:'); c=s.index("Z=np.array([[w['f'][o]"); fs="fs=lambda w,o:sum(a==o and f for a,f in zip(w['l0'],w['F']))\n"
exec(s[:a]+fs+s[b:c])
L,P=lodo(rt('TDS'),3); A=acc('TDS',P); R={d:dict(T=.1,D=.4,S=.25) for d in ds}; A2=acc('TDS',{d:[.1,.4,.25] for d in ds}); print('held-out weights',{d:P[d].round(2).tolist() for d in ds})
for w in D: w['r']=A[w['q']]; w['r2']=A2[w['q']]; w['v']=credit(w['l0'],w['g']); w['h']=credit(w['h1'],w['g']); w['pat']='-'.join(str(n) for _,n in collections.Counter(w['l0']).most_common()); w['any']=w['g'] in w['O']
G=lambda S_,k:np.array([w[k] for w in S_],float)
def row(n,S_): r,d=G(S_,'r'),G(S_,'debate'); print(f"{n:22s} n={len(S_):3d} vote {G(S_,'v').mean():.3f} round1 {G(S_,'h').mean():.3f} rule {r.mean():.3f} (rounded weights {G(S_,'r2').mean():.3f}) debate {d.mean():.3f} | rule-debate {ci(r-d)} | rule-vote {ci(r-G(S_,'v'))} | rule only right {int(((r>d)).sum())}, debate only right {int((r<d).sum())}")
row('all splits',D); [row(d,[w for w in D if w['ds']==d]) for d in ds]; [row(p,[w for w in D if w['pat']==p]) for p in ('3-1','2-2','2-1-1')]; row('right one available',[w for w in D if w['any']])
print('both right %.3f either right %.3f available %.3f'%(np.mean(np.minimum(G(D,'r'),G(D,'debate'))),np.mean(np.maximum(G(D,'r'),G(D,'debate'))),G(D,'any').mean()))
print('all questions: first 400:',{k:round((123+sum(G([w for w in D if w['ds']=='first'],k)))/400,3) for k in('v','r','debate')},'| new 498:',{k:round((sum(U)+G([w for w in D if w['ds']=='new'],k).mean()*split)/(len(U)+split),3) for k in('v','r','debate')})
