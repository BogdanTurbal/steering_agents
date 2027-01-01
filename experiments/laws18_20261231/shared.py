"""Debate with a shared, question-level pull. Next answer ~ softmax(k*own + c*peers + e[q,o]), e[q,o] = tau*right + sigma*normal, the same for all four agents and all rounds.
sigma = 0 is independent judgement; large sigma = shared blind spots. Fitted by simulated marginal likelihood over whole debates; questions held out for the test."""
import json,sys,collections,numpy as np; from common import *; from scipy.optimize import minimize
A=json.load(open('all.json')); G=A['gold']; M=sys.argv[1]; K=4; R=256; rg=np.random.default_rng(0)
P=collections.defaultdict(list)
for w in A['deb']:
    if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1: P[w['q']].append(w)
qs=sorted(P); TR=[]; Q=[]
for a,q in enumerate(qs):
    O=sorted({x for w in P[q] for x in w['H'][0]})[:8]
    for w in P[q]:
        for t in range(len(w['H'])-1):
            x,y=w['H'][t],w['H'][t+1]
            if None in x or len(set(x))==1 or not set(x)<=set(O): continue
            for i in range(4):
                if y[i] in x: TR.append((a,t>0,[[x[i]==o,sum(x[j]==o for j in range(4) if j!=i),o in x,o==G[q],y[i]==o] for o in O]+[[0]*5]*(8-len(O))))
qi=np.array([z[0] for z in TR]); late=np.array([z[1] for z in TR]); Z=np.array([z[2] for z in TR],float); own,pe,mk,rt,ch=np.moveaxis(Z,2,0); EPS=rg.normal(size=(len(qs),R,8)).astype(np.float32); tst=np.array([int(__import__('hashlib').md5(q.encode()).hexdigest(),16)%4==0 for q in qs])
def ll(p,sig=True):
    k1,c1,k2,c2,tau,s=p; s=abs(s) if sig else 0; base=np.where(late[:,None],k2*own+c2*pe,k1*own+c1*pe)+tau*rt; u=np.where(mk>0,base,-1e9)[:,None,:]+s*EPS[qi]*(mk>0)[:,None,:]; u-=u.max(2,keepdims=True); lp=(u*ch[:,None,:]).sum(2)-np.log(np.exp(u).sum(2)); T=np.zeros((len(qs),R)); np.add.at(T,qi,lp); m=T.max(1,keepdims=True); return m[:,0]+np.log(np.exp(T-m).mean(1))
n=np.bincount(qi,minlength=len(qs)); res={}
for nm,sg in(('independent',False),('shared pull',True)):
    f=lambda p:-ll(p,sg)[~tst].sum()/n[~tst].sum()+1e-4*np.square(p).sum(); z=minimize(f,[1.2,1.1,.8,.9,.4,.8],method='Powell',options=dict(maxiter=12,xtol=.01,ftol=1e-5)); res[nm]=z.x; print(M,nm,'own1 peers1 own2 peers2 tau sigma',np.round(z.x if sg else z.x[:5],2),'| held-out error per choice %.4f'%(-ll(z.x,sg)[tst].sum()/n[tst].sum()),flush=True)
g=(ll(res['shared pull'])-ll(res['independent'],False))[tst]; I=rg.integers(0,len(g),(5000,len(g))); z=g[I].sum(1)/n[tst][I].sum(1); print('  gain of shared pull %+.4f [%+.4f, %+.4f], %d test questions, %d choices'%(g.sum()/n[tst].sum(),*np.percentile(z,[2.5,97.5]),len(g),n[tst].sum()))
def sim(p,s,T,N=300,sg=True):
    k1,c1,k2,c2,tau,sig=p; sig=abs(sig) if sg else 0; W=[(w['H'][0],G[q]) for q in qs for w in P[q]]; O=[sorted(set(w)) for w,_ in W]; S=np.repeat(np.array([[O[a].index(x) for x in w] for a,(w,_) in enumerate(W)])[:,None],N,1); S0=S.copy(); g=np.array([O[a].index(b) if b in O[a] else -1 for a,(_,b) in enumerate(W)]); m=np.array([[k<len(o) for k in range(4)] for o in O])[:,None]; r=np.random.default_rng(1); e=sig*r.normal(size=(len(W),N,4))+tau*(np.arange(4)==g[:,None,None]); out=[]
    for t in range(T):
        k,c=(k1,c1) if t==0 else (k2,c2); H=S[...,None]==np.arange(4); cn=H.sum(2); Zz=np.zeros_like(S)
        for i in range(4): u=np.where(m,k*H[:,:,i]+s*c*(cn-H[:,:,i])+e,-1e9); Zz[:,:,i]=(u+r.gumbel(size=u.shape)).argmax(2)
        S=Zz; cn=(S[...,None]==np.arange(4)).sum(2); v=cn+1e-3*(S0[...,None]==np.arange(4)).sum(2); top=v>=v.max(2,keepdims=True)-1e-9; out.append(np.where(g[:,None]>=0,np.take_along_axis(top,np.maximum(g,0)[:,None,None],2)[...,0]/top.sum(2),0).mean())
    return out
F=[w for q in qs for w in P[q] if len(w['H'])==6 or len(set(w['H'][-1]))==1]; cr=lambda v,g:(lambda c:(c.get(g,0)==max(c.values()))/sum(x==max(c.values()) for x in c.values()))(collections.Counter(x for x in v if x)); print('  real: first vote %.3f, round 1 %.3f, end %.3f (%d finished debates)'%(np.mean([cr(w['H'][0],G[w['q']]) for w in F]),np.mean([cr(w['H'][1],G[w['q']]) for w in F]),np.mean([cr(w['H'][-1],G[w['q']]) for w in F]),len(F)))
for s in(0,.25,.5,.75,1,1.5): a=sim(res['shared pull'],s,5); b=sim(res['independent'],s,5,sg=False); print(f'  reaction x{s:<4}: with shared pull, round 1 {a[0]:.3f}, round 5 {a[4]:.3f} | independent {b[0]:.3f}, {b[4]:.3f}',flush=True)
