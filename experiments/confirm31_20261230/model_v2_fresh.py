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
# (2) pooled round-1 choice model
P=[dict(q=q,l0=L0[q],h=hist['debate'][q][1:],s=solo[q][1]) for q in q4]+W
Z,M,Y,Q=data(P); G=np.zeros(Z.shape[:2]+(1,)); r=0
for w in P:
    for i in range(4):
        nx=w['h'][0][i]; s=w['s'][i]
        if not nx: continue
        o_=sorted(set(w['l0'])|{nx}|({s} if s else set()))
        for j,o in enumerate(o_): G[r,j,0]=o==gold[w['q']]
        r+=1
Z=np.concatenate([Z,G],2); uq,inv=np.unique(Q,return_inverse=True); boot=[np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float) for _ in range(200)]
for nm,c in(('V6: tau, equal firmness',[0,1,2,3,6]),('v2: tau + firmness',[0,1,2,3,4,5,6])):
    b=fitc(Z[:,:,c],M,Y); B=np.array([fitc(Z[:,:,c],M,Y,w) for w in boot]); L_=['stays','1 peer','2 peers','3 peers','held alone','moved there alone','tau']; print(nm,len(uq),'questions',len(Y),'choices |',' '.join('%s %.2f [%.2f, %.2f];'%(L_[k],b[j],*np.percentile(B[:,j],[2.5,97.5])) for j,k in enumerate(c)))
