"""Does a hidden pull shared by a panel (same for all reviewers and rounds) also exist for scores? u(s)=k*own+J*peers+g*severity+sigma*eps[panel,s]. Marginal likelihood over 200 draws, 5 folds by program; then spread by round on held-out programs."""
import sys; src=open('scores.py').read().split("\nfor d in (")[0]; exec(src); d=sys.argv[1]
g,_=load(d); roles=[a for a in RO if any(a in {k[1] for k in v} for v in g.values())]; Tm=5; G=[k for k,v in g.items() if all((t,a) in v for t in range(1,Tm+1) for a in roles)]; prog=np.array([k.split('#')[0] for k in G]); u=np.unique(prog); fo=dict(zip(u,rng.permutation(len(u))%5)); sev=(np.arange(5)-2)/2.
Z=np.array([[[g[k][(t,a)] for a in roles] for t in range(1,Tm+1)] for k in G]); act=np.array([[len(set(Z[a,t]))>1 for t in range(Tm-1)] for a in range(len(G))]); W=np.where(act.any(1))[0]; H=np.eye(5)[Z]; C=H.sum(2,keepdims=True)-H; EP=rng.normal(size=(len(G),200,5)); f=np.array([fo[p] for p in prog])
def lp(p,ix,sh):
    k,J,s_,sg=p; v=(k*H[ix,:-1]+J*C[ix,:-1]+s_*sev)[:,None]+(abs(sg)*EP[ix][:,:,None,None] if sh else 0); v=v-v.max(-1,keepdims=True); l=v-np.log(np.exp(v).sum(-1,keepdims=True)); l=(l*H[ix,1:][:,None]).sum(-1).sum(-1); l=(l*act[ix][:,None]).sum(-1); m=l.max(1,keepdims=True); return (m[:,0]+np.log(np.exp(l-m).mean(1)))
P={}; L={}
for sh in(0,1):
    L[sh]=np.zeros(len(G)); P[sh]={}
    for h in range(5): tr=W[f[W]!=h]; te=W[f[W]==h]; P[sh][h]=minimize(lambda p:-lp(p,tr,sh).mean()+.002*p@p,[1.5,1.,-.3,1.],method='BFGS',options=dict(maxiter=40)).x; L[sh][te]=lp(P[sh][h],te,sh)
e=L[1][W]-L[0][W]; uu,ix=np.unique(prog[W],return_inverse=True); I=rng.integers(0,len(uu),(5000,len(uu))); s=np.bincount(ix,e); c=np.bincount(ix); z=s[I].sum(1)/c[I].sum(1); mp=lambda sh:np.mean([np.r_[P[sh][h][:3],abs(P[sh][h][3])] for h in range(5)],0).round(2).tolist()
o=[f'== {d[:24]}: {len(W)} split panels, {len(uu)} programs',f'  without pull own/peer/severity {mp(0)[:3]} | with pull own/peer/severity/sigma {mp(1)}','  gain per panel from a shared pull %+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(z,[2.5,97.5])),f'  spread by round (split panels): real {Z[W].std(2).mean(0).round(2).tolist()}']
for sh in(0,1):
    S=np.zeros((60,len(W),Tm))
    for a,w in enumerate(W):
        k,J,s_,sg=P[sh][f[w]]
        for b in range(60):
            x=Z[w,0]; S[b,a,0]=x.std(); ep=abs(sg)*rng.normal(size=5)*sh
            for t in range(1,Tm):
                if len(set(x))>1: h_=np.eye(5)[x]; v=k*h_+J*(h_.sum(0)-h_)+s_*sev+ep; x=(v+rng.gumbel(size=v.shape)).argmax(1)
                S[b,a,t]=x.std()
    o.append(f'     simulated {"with" if sh else "without"} shared pull {S.mean((0,1)).round(2).tolist()}')
print('\n'.join(o))
