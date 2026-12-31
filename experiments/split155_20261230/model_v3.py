"""Unequal stubbornness: does an agent that wavers alone (solo round 1) or thought longer (round-0 tokens) hold its answer less in debate?"""
import io,contextlib
src=open('model_v2.py').read().split("base_=[0,1,2,3,4]")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
T0={q:[math.log(R0[f'r0|{q}|a{i}']['out']) for i in range(1,5)] for q in q4}; mt=np.mean([t for q in q4 for t in T0[q]])
solo=hist['solo']; NF=11
# columns: 0 logpi 1 own 2-4 peers 5 gold 6 check 7 inpair 8 own*held alone 9 own*tokens 10 option the agent moved to alone
def rowsB(a):
    X=[];y=[];Q=[];me=[]
    for q in q4:
        u,v=pair[q]; du=lg(dv(q,u),dv(q,v))
        for i in range(4):
            own=L0[q][i]; peers=[L0[q][j] for j in range(4) if j!=i]; nx=hist[a][q][1][i]; s=solo[q][1][i]
            if not nx: continue
            opts=sorted(set(Fr[q])|set(L0[q])|{gold[q],nx,u,v}|({s} if s else set()))
            X.append(np.array([[math.log((Fr[q].count(o)+.25)/6.5),o==own,*(peers.count(o)==m for m in(1,2,3)),o==gold[q],du/2 if o==u else -du/2 if o==v else 0,o in(u,v),(o==own)*(s==own),(o==own)*(T0[q][i]-mt),(o==s)*(s!=own)] for o in opts],float)); y.append(opts.index(nx)); Q.append(q); me.append((q,i))
    mx=max(map(len,X)); Z=np.zeros((len(X),mx,NF)); M=np.full((len(X),mx),-1e9)
    for i,x in enumerate(X): Z[i,:len(x)]=x; M[i,:len(x)]=0
    return Z,M,np.array(y),np.array(Q)
B0=[0,1,2,3,4]; sets={'V6 without tau':B0,'V6 with tau':B0+[5],'+ held alone':B0+[8,10],'+ tokens':B0+[9],'+ held alone + tokens':B0+[8,9,10],'+ held + tokens + checking':B0+[6,7,8,9,10],'  ... + tau':B0+[5,6,7,8,9,10]}
for a in('debate','labels'):
    Z,M,y,Q=rowsB(a); fo=np.array([fold[q] for q in Q]); uq,inv=np.unique(Q,return_inverse=True); ref=None; print(f'== round 1, {a}: CV log-loss')
    for nm,c in sets.items():
        l=np.zeros(len(y))
        for f in range(10): b=fitc(Z[fo!=f][:,:,c],M[fo!=f],y[fo!=f]); l[fo==f]=-ll(b,Z[fo==f][:,:,c],M[fo==f],y[fo==f])[0]
        s=np.bincount(inv,l); ref=s if ref is None else ref; e=ref-s; k=np.percentile([e[rng.integers(0,len(e),len(e))].sum()/len(y) for _ in range(4000)],[2.5,97.5]); print(f'  {nm:28s} {l.mean():.3f} gain {e.sum()/len(y):+.3f} [{k[0]:+.3f}, {k[1]:+.3f}]')
    c=sets['  ... + tau']; b=fitc(Z[:,:,c],M,y); B=np.array([fitc(Z[:,:,c],M,y,np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float)) for _ in range(150)])
    for n_,i in(('tau',5),('checking',6),('held alone',8),('tokens',9),('moved alone to',10)): j=c.index(i); print('   %-15s %.2f [%.2f, %.2f]'%(n_,b[j],*np.percentile(B[:,j],[2.5,97.5])))
# plain rates
for a in('debate','labels'):
    r=collections.defaultdict(list)
    for q in q4:
        for i in range(4):
            r[(sum(L0[q][j]==L0[q][i] for j in range(4))-1,solo[q][1][i]==L0[q][i])].append(hist[a][q][1][i]==L0[q][i])
    print(a,'keeps answer after round 1, by (peers agreeing, held alone):',{k:(round(np.mean(v),2),len(v)) for k,v in sorted(r.items())})
# are firm agents right more often? same question, someone right and someone wrong
z=[]; 
for q in q4:
    s=[solo[q][1][i]==L0[q][i] for i in range(4)]; g=[L0[q][i]==gold[q] for i in range(4)]
    if any(g) and not all(g): z.append(np.mean([s[i] for i in range(4) if g[i]])-np.mean([s[i] for i in range(4) if not g[i]]))
z=np.array(z); print('right agents hold alone more often than wrong ones by %.2f [%.2f, %.2f] (n=%d questions)'%(z.mean(),*np.percentile(rng.choice(z,(10000,len(z))).mean(1),[2.5,97.5]),len(z)))
