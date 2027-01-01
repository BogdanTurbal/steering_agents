"""Best reading of a debate according to the hidden-field model. For each candidate o: score = log P(first votes | o right) + log P(all moves up to round T | o right), averaged over the unknown shared pull
and (optional) a private pull of each agent rho*xi[i,o]. Parameters fitted without the test fold (5 folds by question), then the rule picks the best candidate."""
import json,sys,collections,hashlib,math,numpy as np,torch
torch.set_num_threads(2); M=sys.argv[1]; PRIV=len(sys.argv)>2; A=json.load(open('all.json')); G=A['gold']; R=256; rng=np.random.default_rng(0)
D=[w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]; n=len(D); K=4
F=np.zeros((n,5,4,K,3),np.float32); act=np.zeros((n,5,4),np.float32); mk=np.zeros((n,K),np.float32); rt=np.zeros((n,K),np.float32); v0=np.zeros((n,K),np.float32)
for a,w in enumerate(D):
    O=sorted(set(w['H'][0])); w['O']=O; mk[a,:len(O)]=1; rt[a,:len(O)]=[o==G[w['q']] for o in O]; v0[a,:len(O)]=[w['H'][0].count(o) for o in O]
    for t in range(len(w['H'])-1):
        x,y=w['H'][t],w['H'][t+1]
        if not set(x)<=set(O) or len(set(x))==1: continue
        for i in range(4):
            if y[i] in x:
                act[a,t,i]=1
                for j,o in enumerate(O): F[a,t,i,j]=[x[i]==o,sum(x[z]==o for z in range(4) if z!=i),y[i]==o]
F,act,mk,rt,v0=map(torch.tensor,(F,act,mk,rt,v0)); fold=np.array([int(hashlib.md5(w['q'].encode()).hexdigest(),16)%5 for w in D]); EP=torch.tensor(rng.normal(size=(n,R,1,1,K)),dtype=torch.float32); XI=torch.tensor(rng.normal(size=(n,R,1,4,K)),dtype=torch.float32)
late=torch.tensor([0,1,1,1,1]).bool(); mm=mk[:,None,None,None,:]
def moves(p,r,T,ix):   # log P(moves in rounds 1..T) per draw, if r marks the right option (n,K)
    k1,c1,k2,c2,ta,s,rh=p; k=torch.where(late,k2,k1)[None,:,None,None]; c=torch.where(late,c2,c1)[None,:,None,None]; u=(k*F[ix][...,0]+c*F[ix][...,1])[:,None]+s*EP[ix]+(rh*XI[ix] if PRIV else 0)+ta*r[:,None,None,None,:]; u=u.masked_fill(mm[ix]==0,-1e9)
    pres=(F[ix][...,0]+F[ix][...,1])[:,None]>0; u=torch.where(pres,u,torch.full_like(u,-1e9)) ; u=torch.where(act[ix][:,None,:,:,None]>0,u,torch.zeros_like(u)); lp=(torch.log_softmax(u,-1).clamp(min=-1e6)*F[ix][:,None,...,2]).sum(-1)*act[ix][:,None]; return torch.logsumexp(lp[:,:,:T].sum((2,3)),1)-math.log(R)
def fitp(ix):
    p=torch.tensor([1.7,1.6,1.1,1.1,.8,1.2,.5],requires_grad=True); o=torch.optim.LBFGS([p],max_iter=25,line_search_fn='strong_wolfe')
    def c(): o.zero_grad(); L=-moves(p,rt[ix],5,ix).mean()+.002*(p**2).sum(); L.backward(); return L
    o.step(c); p=p.detach()
    b=torch.tensor([.2],requires_grad=True); h=torch.tensor([z for z in ix.tolist() if rt[z].sum()>0]); o=torch.optim.LBFGS([b],max_iter=30)
    def c2(): o.zero_grad(); L=-(torch.log_softmax((b*v0[h]).masked_fill(mk[h]==0,-1e9),1)*rt[h]).sum(1).mean(); L.backward(); return L
    o.step(c2); return p,b.detach()
cr=lambda s:((s>=s.max(1,keepdims=True)-1e-6)*rt.numpy()).sum(1)/(s>=s.max(1,keepdims=True)-1e-6).sum(1)
def vote(t,w): h=w['H'][min(t,len(w['H'])-1)]; c=collections.Counter(x for x in h if x); m=max(c.values()); z=[o for o in c if c[o]==m]; return (G[w['q']] in z)/len(z)
Q={f'field rule, {T} round{"s"*(T>1)}':np.zeros(n) for T in(1,2,5)}; Q['log score']=np.zeros((n,2)); ps=[]
for k in range(5):
    tr=torch.tensor(np.where(fold!=k)[0]); te=torch.tensor(np.where(fold==k)[0]); p,b=fitp(tr); ps.append(p.numpy().round(2))
    with torch.no_grad():
        for T in(1,2,5):
            s=torch.full((n,K),-1e9)
            for j in range(K): r=torch.zeros(len(te),K); r[:,j]=1; s[te,j]=moves(p,r,T,te)+b*v0[te,j]
            s=s.masked_fill(mk==0,-1e9).numpy(); z=cr(s); Q[f'field rule, {T} round{"s"*(T>1)}'][te.numpy()]=z[te.numpy()]
        Q['log score'][te.numpy(),0]=moves(p,rt[te],5,te).numpy()
print(M,'private pull' if PRIV else '',n,'splits; parameters (own1 peers1 own2 peers2 tau sigma rho):',np.mean(ps,0).round(2).tolist(),'| held-out log-likelihood of a debate %.4f'%Q['log score'][:,0].mean())
q=np.array([w['q'] for w in D]); u,ix=np.unique(q,return_inverse=True); I=rng.integers(0,len(u),(6000,len(u))); 
def ci(e): s=np.bincount(ix,e); c=np.bincount(ix); z=s[I].sum(1)/c[I].sum(1); return '%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(z,[2.5,97.5]))
B={t:np.array([vote(t,w) for w in D]) for t in(0,1,2,5)}; print('  votes: first %.3f, after 1 %.3f, after 2 %.3f, after 5 %.3f'%tuple(B[t].mean() for t in(0,1,2,5)))
for T in(1,2,5): z=Q[f'field rule, {T} round{"s"*(T>1)}']; print(f'  field rule after {T}: {z.mean():.3f} | minus vote after {T}: {ci(z-B[T])} | minus full debate: {ci(z-B[5])}')
np.save(f'decode_{M}{"_priv" if PRIV else ""}.npy',Q['log score'][:,0])
