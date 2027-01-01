"""Does a hidden pull shared by a panel (same for all reviewers and rounds) also exist for scores? u(s)=k*own+J*peers+g*severity+sigma*eps[panel,s]. Marginal likelihood over 200 draws, 5 folds by program; then spread by round on held-out programs."""
import sys; src=open('scores.py').read().split("\nfor d in (")[0]; exec(src); d=sys.argv[1]
g,_=load(d); roles=[a for a in RO if any(a in {k[1] for k in v} for v in g.values())]; Tm=5; G=[k for k,v in g.items() if all((t,a) in v for t in range(1,Tm+1) for a in roles)]; prog=np.array([k.split('#')[0] for k in G]); u=np.unique(prog); fo=dict(zip(u,rng.permutation(len(u))%5)); sev=(np.arange(5)-2)/2.
Z=np.array([[[g[k][(t,a)] for a in roles] for t in range(1,Tm+1)] for k in G]); act=np.array([[len(set(Z[a,t]))>1 for t in range(Tm-1)] for a in range(len(G))]); W=np.where(act.any(1))[0]; H=np.eye(5)[Z]; C=H.sum(2,keepdims=True)-H; EP=rng.normal(size=(len(G),200,5)); MODE=sys.argv[2]; sg_=np.arange(5); own=Z[:,:-1][...,None]; Cp=C[:,:-1]; LO=Cp*(sg_<own); HI=Cp*(sg_>own); EQ=Cp*(sg_==own); MU=(Z.sum(2,keepdims=True)-Z)[:,:-1][...,None]/(len(roles)-1); AV=-(sg_-MU)**2; RP=np.eye(len(roles))[None,None,:,:,None]*sev; NR=len(roles); f=np.array([fo[p] for p in prog])
nb={'old':3,'asym':5,'asym+avg':6,'asym+role':5+NR}[MODE]
def lp(p,ix,sh):
    v=p[0]*H[ix,:-1]
    if MODE=='old': v=v+p[1]*Cp[ix]+p[2]*sev
    else: v=v+p[1]*EQ[ix]+p[2]*LO[ix]+p[3]*HI[ix]+p[4]*sev
    if MODE=='asym+avg': v=v+p[5]*AV[ix]
    if MODE=='asym+role': v=v+(p[5:5+NR,None,None]*np.eye(NR)[:,:,None]*sev).sum(0)
    v=v[:,None]+(abs(p[-1])*EP[ix][:,:,None,None] if sh else 0); v=v-v.max(-1,keepdims=True); l=v-np.log(np.exp(v).sum(-1,keepdims=True)); l=(l*H[ix,1:][:,None]).sum(-1).sum(-1); l=(l*act[ix][:,None]).sum(-1); m=l.max(1,keepdims=True); return m[:,0]+np.log(np.exp(l-m).mean(1))
P={}; L={}
for sh in(0,1):
    L[sh]=np.zeros(len(G)); P[sh]={}
    for h in range(5): tr=W[f[W]!=h]; te=W[f[W]==h]; P[sh][h]=minimize(lambda p:-lp(p,tr,sh).mean()+.002*p@p,np.r_[1.5,np.ones(nb-1)*.5,1.],method='BFGS',options=dict(maxiter=30)).x; L[sh][te]=lp(P[sh][h],te,sh)
e=L[1][W]-L[0][W]; uu,ix=np.unique(prog[W],return_inverse=True); I=rng.integers(0,len(uu),(5000,len(uu))); s=np.bincount(ix,e); c=np.bincount(ix); z=s[I].sum(1)/c[I].sum(1)
print(f'{d[:22]:22s} {MODE:10s} loss per panel without pull {-L[0][W].mean():.3f}, with {-L[1][W].mean():.3f} | gain %+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(z,[2.5,97.5])),flush=True)
