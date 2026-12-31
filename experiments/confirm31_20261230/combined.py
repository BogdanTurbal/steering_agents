"""Rule combining blind checks and firmness: fitted on the OLD 3-1 splits only, scored on the fresh ones."""
import os,io,contextlib
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'analyze.py')).read().replace('os.path.dirname(os.path.abspath(__file__))',"'"+os.path.dirname(os.path.abspath(__file__))+"'")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
old=[]
for q in q4:
    c=collections.Counter(L0[q]).most_common()
    if [n for _,n in c]!=[3,1]: continue
    a,b=c[0][0],c[1][0]; old.append(dict(q=q,l0=L0[q],a=a,b=b,n=8*sum(x==b for x,_ in D[q])/len(D[q]),s=solo[q][1],vote=a==gold[q],lone=b==gold[q],debate=rows['debate r5 (judge on ties)'][q]))
hold=lambda w,o:sum(w['s'][i]==w['l0'][i]==o for i in range(4))
F={'checks only':lambda w:[1,w['n']-4],'firmness only':lambda w:[1,hold(w,w['b']),hold(w,w['a'])-3],'checks + firmness':lambda w:[1,w['n']-4,hold(w,w['b']),hold(w,w['a'])-3]}
dec=[w for w in old if w['vote'] or w['lone']]; print('old splits',len(old),'with a right answer among the two',len(dec),'| fresh',len(W))
for nm,f in F.items():
    X=np.array([f(w) for w in dec],float); y=np.array([w['lone'] for w in dec],float); b=minimize(lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.1*b[1:]@b[1:],np.zeros(X.shape[1])).x
    r=np.array([(w['b'] if np.dot(f(w),b)>0 else w['a'])==gold[w['q']] for w in W],float); s=[np.dot(f(w),b) for w in W if w['lone']]; t=[np.dot(f(w),b) for w in W if w['vote']]; auc=np.mean([(u>v)+.5*(u==v) for u in s for v in t])
    print(f'{nm:20s} weights {b.round(2)} | fresh acc {r.mean():.3f} vs debate {ci(r-g("debate"))} vs vote {ci(r-g("vote"))} | AUC lone-right vs majority-right {auc:.2f}')
for nm,S_ in(('old',old),('fresh',W)):
    print(nm,{('lone holds' if h else 'lone wavers'):(len(z),'lone right %.2f majority right %.2f'%(np.mean([w['lone'] for w in z]),np.mean([w['vote'] for w in z]))) for h in(1,0) for z in[[w for w in S_ if hold(w,w['b'])==h]]})
