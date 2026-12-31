"""Can a measured 'checking preference' (blind duel votes) replace tau, which needs the right answer? All scores cross-validated by question."""
import io,contextlib
src=open('predict.py').read().split("q4=[q for q in split")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
lg=lambda a,b,c=.5: math.log((a+c)/(b+c))
pair={}
for k in J:
    p=k.split('|')
    if p[0]=='duel': pair[p[1]]=tuple(sorted(p[2:4]))
def top(q):   # leader first
    a,b=pair[q]; return (a,b) if L0[q].count(a)>=L0[q].count(b) else (b,a)
q4=[q for q in split if len(Fr[q])==4 and len(D[q])>=7]
dv=lambda q,o:sum(x==o for x,_ in D[q])
fold={q:i%10 for i,q in enumerate(rng.permutation(q4))}
fin=lambda a,q:(lambda h,o:lead(h) or o)(hist[a][q][5],None)
# ---- 1. agent level: conditional logit for the next answer
def rowsA(a,ts):
    X=[];y=[];Q=[]
    for q in q4:
        u,v=pair[q]; du=lg(dv(q,u),dv(q,v))
        for t in ts:
            for i in range(4):
                own=hist[a][q][t][i]; peers=[hist[a][q][t][j] for j in range(4) if j!=i]; nx=hist[a][q][t+1][i]
                if not nx: continue
                opts=sorted(set(Fr[q])|set(filter(None,hist[a][q][t]))|{gold[q],nx,u,v})
                X.append(np.array([[math.log((Fr[q].count(o)+.25)/6.5),o==own,*(peers.count(o)==m for m in(1,2,3)),o==gold[q],du/2 if o==u else -du/2 if o==v else 0,o in(u,v)] for o in opts],float)); y.append(opts.index(nx)); Q.append(q)
    mx=max(map(len,X)); Z=np.zeros((len(X),mx,8)); M=np.full((len(X),mx),-1e9)
    for i,x in enumerate(X): Z[i,:len(x)]=x; M[i,:len(x)]=0
    return Z,M,np.array(y),np.array(Q)
def ll(b,Z,M,y): u=Z@b+M; m=u.max(1,keepdims=True); p=np.exp(u-m); s=p.sum(1); n=np.arange(len(y)); return u[n,y]-m[:,0]-np.log(s),p/s[:,None]
def fitc(Z,M,y,w=None):
    w=np.ones(len(y)) if w is None else w
    def f(b): l,p=ll(b,Z,M,y); g=Z[np.arange(len(y)),y]-(p[...,None]*Z).sum(1); return -(w*l).sum()+.05*b@b,-(w[:,None]*g).sum(0)+.1*b
    return minimize(f,np.zeros(Z.shape[2]),jac=True,method='L-BFGS-B').x
base_=[0,1,2,3,4]; sets={'V6 without tau':base_,'V6 with tau (uses right answer)':base_+[5],'checking replaces tau':base_+[6,7],'checking + tau':base_+[5,6,7],'no own-knowledge, checking':[1,2,3,4,6,7]}
for a in('debate','labels'):
    Z,M,y,Q=rowsA(a,[0]); fo=np.array([fold[q] for q in Q]); uq,inv=np.unique(Q,return_inverse=True); ref=None
    print(f'== round 1, {a}: {len(y)} choices; CV log-loss (lower is better)')
    for nm,c in sets.items():
        l=np.zeros(len(y))
        for f in range(10): b=fitc(Z[fo!=f][:,:,c],M[fo!=f],y[fo!=f]); l[fo==f]=-ll(b,Z[fo==f][:,:,c],M[fo==f],y[fo==f])[0]
        s=np.bincount(inv,l); ref=s if ref is None else ref; e=ref-s; ci_=np.percentile([e[rng.integers(0,len(e),len(e))].sum()/len(y) for _ in range(4000)],[2.5,97.5]); print(f'  {nm:34s} {l.mean():.3f}  gain over first {e.sum()/len(y):+.3f} [{ci_[0]:+.3f}, {ci_[1]:+.3f}]')
    c=sets['checking + tau']; b=fitc(Z[:,:,c],M,y); B=np.array([fitc(Z[:,:,c],M,y,np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float)) for _ in range(150)]); t0=fitc(Z[:,:,base_+[5]],M,y)[5]
    print('  tau alone %.2f -> with checking %.2f [%.2f, %.2f]; checking weight %.2f [%.2f, %.2f]; own knowledge %.2f'%(t0,b[5],*np.percentile(B[:,5],[2.5,97.5]),b[6],*np.percentile(B[:,6],[2.5,97.5]),b[0]))
# ---- 2. question level: which of the top two does the panel end on? (no right answer used)
def fl(X,y):
    f=lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.05*b@b; return minimize(f,np.zeros(X.shape[1])).x
feat={'votes':lambda q,u,v:L0[q].count(u)-L0[q].count(v),'fresh':lambda q,u,v:lg(Fr[q].count(u),Fr[q].count(v)),'check':lambda q,u,v:lg(dv(q,u),dv(q,v))}
P2={}
for a in('debate','labels','solo'):
    R=[(q,*top(q)) for q in q4 if fin(a,q) in pair[q]]; y=np.array([fin(a,q)==u for q,u,v in R],float); fo=np.array([fold[r[0]] for r in R]); print(f'== final answer, {a}: {len(R)} panels end on one of the top two; Brier')
    for S_ in(['votes'],['votes','fresh'],['votes','check'],['votes','fresh','check']):
        X=np.array([[feat[s](*r) for s in S_] for r in R],float); p=np.zeros(len(y))
        for f in range(10): b=fl(X[fo!=f],y[fo!=f]); p[fo==f]=1/(1+np.exp(-X[fo==f]@b))
        P2[a,'+'.join(S_)]={r[0]:(p[i],r[1]) for i,r in enumerate(R)}; e=None
        if S_==['votes']: r0_=(p-y)**2
        e=r0_-(p-y)**2; c_=np.percentile(rng.choice(e,(5000,len(e))).mean(1),[2.5,97.5]); print(f'  {"+".join(S_):20s} {((p-y)**2).mean():.3f}  gain {e.mean():+.3f} [{c_[0]:+.3f}, {c_[1]:+.3f}]  AUC-like acc {np.mean((p>.5)==y):.2f}  weights {fl(X,y).round(2)}')
o=[q for q in q4 if fin('debate',q) and fin('labels',q)]; print('chance floor from debate vs labels: %.3f'%(np.mean([fin('debate',q)!=fin('labels',q) for q in o])/2))
# ---- 3. do repeated checks share mistakes?  variance of duel share between questions vs coin flips
x=np.array([dv(q,top(q)[0]) for q in q4]); n=8; m=x.mean()/n; v=x.var(ddof=1); icc=(v/(n*m*(1-m))-1)/(n-1); print('checks: ICC %.2f, 8 checks worth %.1f independent ones; checks agree 8-0 on %.2f'%(icc,8/(1+7*icc),np.mean((x==0)|(x==8))))
gq=[q for q in q4 if gold[q] in pair[q]]; sh=np.array([dv(q,gold[q])/8 for q in gq]); print('gold in pair',len(gq),'mean check right %.2f'%sh.mean(),'checking leans to right answer: >.5 on %.2f, =.5 on %.2f, <.5 on %.2f'%tuple(np.mean(z) for z in(sh>.5,sh==.5,sh<.5)))
