"""Debate model v2 (firmness). (1) Frozen on OLD 3-1 splits, predict on fresh ones whether the majority answer survives 5 rounds, without the key. (2) Is tau still needed once firmness is in? Pooled round-1 choices."""
import os,io,contextlib
H=os.path.dirname(os.path.abspath(__file__)); src=open(H+'/analyze.py').read().replace('os.path.dirname(os.path.abspath(__file__))',repr(H))
with contextlib.redirect_stdout(io.StringIO()): exec(src)
old=[]
for q in q4:
    c=collections.Counter(L0[q]).most_common()
    if [n for _,n in c]==[3,1]: a,b=c[0][0],c[1][0]; old.append(dict(q=q,l0=L0[q],a=a,b=b,n=8*sum(x==b for x,_ in D[q])/len(D[q]),s=solo[q][1],h=hist['debate'][q][1:],vote=a==gold[q],lone=b==gold[q]))
end=lambda w:(lead(w['h'][4])==w['a']); hold=lambda w,o:sum(w['s'][i]==w['l0'][i]==o for i in range(4))
F={'count only (constant)':lambda w:[1],'V6-style: + right answer known':lambda w:[1,w['lone'],w['vote']],'v2: + firmness':lambda w:[1,hold(w,w['b']),hold(w,w['a'])-3],'v2 + checks':lambda w:[1,hold(w,w['b']),hold(w,w['a'])-3,w['n']-4],'v2 + right answer known':lambda w:[1,hold(w,w['b']),hold(w,w['a'])-3,w['lone'],w['vote']]}
yo_=np.array([end(w) for w in old],float); y=np.array([end(w) for w in W],float); print('majority answer survives: old %.3f (n=%d) fresh %.3f (n=%d)'%(yo_.mean(),len(old),y.mean(),len(W))); ref=None
for nm,f in F.items():
    X=np.array([f(w) for w in old],float); b=minimize(lambda b:(np.logaddexp(0,X@b)-yo_*(X@b)).sum()+.1*b[1:]@b[1:],np.zeros(X.shape[1])).x; p=1/(1+np.exp(-np.array([f(w) for w in W],float)@b)); e=(p-y)**2; ref=e if ref is None else ref
    auc=np.mean([(u>v)+.5*(u==v) for u in p[y==1] for v in p[y==0]]); print(f'{nm:32s} sq err {e.mean():.4f} gain {ci(ref-e)} AUC {auc:.2f} coef {b.round(2)}')
for nm,S_ in(('old',old),('fresh',W)): print(nm,'majority overturned: lone holds %.2f, lone wavers %.2f | all 3 majority hold %.2f, some waver %.2f'%tuple(1-np.mean([end(w) for w in S_ if g_(w)]) for g_ in(lambda w:hold(w,w['b']),lambda w:not hold(w,w['b']),lambda w:hold(w,w['a'])==3,lambda w:hold(w,w['a'])<3)))
print('=====')
for nm,S_ in(('old',old),('fresh',W)):
    a=np.array([not end(w) for w in S_],float); m=np.array([hold(w,w['a'])<3 for w in S_]); d=[(lambda i:a[i][m[i]].mean()-a[i][~m[i]].mean())(rng.integers(0,len(a),len(a))) for _ in range(5000)]
    print(nm,'flips: some majority waver %d/%d, all hold %d/%d, diff %.2f [%.2f, %.2f]'%(a[m].sum(),m.sum(),a[~m].sum(),(~m).sum(),a[m].mean()-a[~m].mean(),*np.nanpercentile(d,[2.5,97.5])),'| share of all flips explained %.2f'%(a[m].sum()/a.sum()))
    for t,z in(('waver',m),('hold',~m)): print('   majority',t,'majority right %.2f lone right %.2f neither %.2f'%(np.mean([w['vote'] for w,k in zip(S_,z) if k]),np.mean([w['lone'] for w,k in zip(S_,z) if k]),np.mean([not w['vote'] and not w['lone'] for w,k in zip(S_,z) if k])))
f=F['v2: + firmness']; X=np.array([f(w) for w in old],float); b=minimize(lambda b:(np.logaddexp(0,X@b)-yo_*(X@b)).sum()+.1*b[1:]@b[1:],np.zeros(3)).x; s=np.array([f(w) for w in W],float)@b
A_=lambda i:np.mean((s[i][y[i]==1][:,None]>s[i][y[i]==0])+.5*(s[i][y[i]==1][:,None]==s[i][y[i]==0])); print('fresh AUC %.2f [%.2f, %.2f]'%(A_(np.arange(len(y))),*np.percentile([A_(rng.integers(0,len(y),len(y))) for _ in range(3000)],[2.5,97.5])))
