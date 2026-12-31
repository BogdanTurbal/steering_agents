import io,contextlib
src=open('confidence.py').read().split("# does confidence track")[0].replace("range(150)","range(2)")
with contextlib.redirect_stdout(io.StringIO()): exec(src)
base_=[ix(k) for k in ('stay','p1','p2','p3','soloshare','theta','peers*h')]
for a in('debate','labels'):
    Z,M,y,Q=rowsC(a); g=Z[...,ix('tau')]; st=Z[...,ix('stay')]; pr=Z[...,ix('npeers')]>0
    chk=np.zeros(g.shape); r=0
    for q in q4:   # blind-check preference
        u,v=pair[q]; du=lg(dv(q,u),dv(q,v))/2
        for i in range(4):
            nx=hist[a][q][1][i]; s=S_[q][1][i]
            if not nx: continue
            for j,o in enumerate(sorted(set(Fr[q])|set(L0[q])|{gold[q],nx}|({s} if s else set()))): chk[r,j]=du if o==u else -du if o==v else 0
            r+=1
    E=np.stack([g*st,g*(1-st)*pr,g*(1-st)*(1-pr),chk],-1); Z=np.concatenate([Z[:,:,base_],g[...,None],E],2); n=len(base_); uq,inv=np.unique(Q,return_inverse=True); W_=[np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float) for _ in range(200)]
    for nm,c,sh in(('all signals + checks, one tau',list(range(n))+[n+4,n],{'tau':n}),('tau split',list(range(n))+[n+4,n+1,n+2,n+3],{'keep own right answer':n+1,'adopt a peer\'s right answer':n+2,'right answer nobody else gave':n+3})):
        b=fitc(Z[:,:,c],M,y); B=np.array([fitc(Z[:,:,c],M,y,w) for w in W_]); print(a,nm,{k:'%.2f [%.2f, %.2f]'%(b[c.index(i)],*np.percentile(B[:,c.index(i)],[2.5,97.5])) for k,i in sh.items()})
    m=collections.defaultdict(list)
    for q in q4:
        for i in range(4):
            nx=hist[a][q][1][i]; own=L0[q][i]; m['right agent keeps' if own==gold[q] else 'wrong agent, right peer present: switches to right' if gold[q] in L0[q] else 'x'].append(nx==own if own==gold[q] else nx==gold[q])
    print('   ',{k:'%.2f (%d)'%(np.mean(v),len(v)) for k,v in m.items() if k!='x'})
