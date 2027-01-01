"""After the failure of one shared pull: part rho of the pull shared by all protocols, the rest redrawn per protocol. Which rho fits agreement, and does it then also give the pooling result? Exploratory."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('onepull.py').read())
def sim2(rho,s,ta,rt,reps=200,n=11):
    k1,c1,k2,c2=1.49,1.42,.91,1.03; r=np.zeros((len(S),3))
    for z,k in enumerate(S):
        O=sorted(set(f0[k])); K=len(O); g=np.array([o==gold[k] for o in O]); e=s*(np.sqrt(rho)*rng.normal(size=(reps,1,K))+np.sqrt(1-rho)*rng.normal(size=(reps,n,K)))+ta*g; a=np.tile([O.index(x) for x in f0[k]],(reps,n,1)); C0=np.eye(K)[a].sum(2)
        for t in range(5): H=np.eye(K)[a]; kk,cc=(k1,c1) if t==0 else (k2,c2); v=rt*(kk*H+cc*(H.sum(2,keepdims=True)-H))+e[:,:,None]; a=(v+rng.gumbel(size=v.shape)).argmax(3)
        C=np.eye(K)[a].sum(2)+1e-2*C0+1e-4*rng.random((reps,n,K)); w=C.argmax(2); W=np.eye(K)[w].sum(1); r[z]=((W*(W-1)).sum(1)/(n*(n-1))).mean(),g[w].mean(),g[(W+1e-3*rng.random(W.shape)).argmax(1)].mean()
    return r.mean(0)
print('measured: agreement %.3f, one protocol %.3f, pool %.3f'%(m.mean(),np.mean([ac[n].mean() for n in P]),pl.mean()))
for rho in(1,.75,.5,.25,0): print('  shared part %.2f, tau .83: agreement %.3f, one %.3f, pool %.3f'%(rho,*sim2(rho,1.46,.83,1)),' | tau 0: agreement %.3f, one %.3f, pool %.3f'%tuple(sim2(rho,1.46,0.,1)),flush=True)
sm=[p for p in P if p in('corridor_consults','ranked_ballot','sealed_appeals')]; ot=[p for p in P if p not in sm]
G=lambda pr:ci(np.mean([[F[a][k]==F[b][k] for k in S] for a,b in pr],0)); print('agreement inside the group closest to debate',G(list(itertools.combinations(['debate']+sm,2))),'| inside the others',G(list(itertools.combinations(ot,2))),'| across',G(list(itertools.product(['debate']+sm,ot))))
mj=np.array([top(f0[k])[0] if len(top(f0[k]))==1 else None for k in S],object); w=np.array([x is not None for x in mj]); print('splits with one leading first answer',w.sum(),'; protocol keeps the leader:',{n:round(float(np.mean([F[n][k]==x for k,x in zip(S,mj) if x is not None])),2) for n in F})
