"""Debate model with a hidden pull split in parts. Next answer among held answers ~ softmax( k*own + c*peers + tau*gold + b*firstvotes + pull ), round 1 has its own k,c.
pull(answer) = sQ*z[question] + sR*z[run] + sF*z[run,round] (all shared by the 4 agents) + sA*z[run,agent].  Marginal likelihood by nested Monte Carlo, on the GPU."""
import numpy as np,torch,collections
dev='mps' if torch.backends.mps.is_available() else 'cpu'; F32=torch.float32
class Data:
    def __init__(s,D,gold,T=5,skip0=False):
        A=max(len(w['H'][0]) for w in D); s.A=A
        """D: list of dict(q,run?,H=[labels per round],grp?)"""
        R=[];s.LL=[];s.X=None;s.qs=sorted({w['q'] for w in D}); qi={q:i for i,q in enumerate(s.qs)}; opt=collections.defaultdict(list); s.D=D; bl=sorted({str(w.get('blk',i)) for i,w in enumerate(D)}); bi={b:i for i,b in enumerate(bl)}; s.nb=len(bl)
        for d,w in enumerate(D):
            bk=bi[str(w.get('blk',d))]; H=w['H']; n=len(H[0]); O=opt[w['q']]; [O.append(x) for h in H for x in h if x and x not in O]
            for t in range(1 if skip0 else 0,min(T,len(H)-1)):
                a,b=H[t],H[t+1]
                if None in a or len(set(a))==1: continue
                L=sorted(set(a)); L4=L+[None]*(A-len(L)); ok=[x in L for x in b]
                if not any(ok): continue
                s.LL.append((w['q'],L)); f=H[0]; p=H[t-1] if t else a
                R.append((bk,qi[w['q']],t,[O.index(x) if x else 0 for x in L4],[x is not None for x in L4],[[i<n and a[i]==x and x is not None for x in L4] for i in range(A)],[[sum(a[j]==x for j in range(n) if j!=i) if x else 0 for x in L4] for i in range(A)],[L.index(x) if x in L else 0 for x in b]+[0]*(A-n),ok+[False]*(A-n),[f.count(x) if (x and t) else 0 for x in L4],[x is not None and x==gold.get(w['q']) for x in L4],w.get('grp',0),[a.count(x)-p.count(x) if x else 0 for x in L4]))
        g=lambda j,ty: torch.tensor(np.array([r[j] for r in R]),dtype=ty,device=dev); L=torch.long
        s.run,s.q,s.t,s.o=g(0,L),g(1,L),g(2,L),g(3,L); s.m,s.own,s.pe,s.y,s.ok=g(4,torch.bool),g(5,F32),g(6,F32),g(7,L),g(8,F32); s.f0,s.gd,s.g,s.gain=g(9,F32),g(10,F32),g(11,L),g(12,F32)
        s.n=len(R); s.K=max(map(len,opt.values())); s.nr=s.nb; s.nq=len(s.qs); s.na=np.bincount(s.q.cpu().numpy(),s.ok.sum(1).cpu().numpy(),s.nq); s.Z=None
    def cov(s,fs):
        """fs: functions (question, answer) -> number; used through weights x0,x1,..."""
        s.X=torch.tensor(np.array([[[f(q,L[j]) if j<len(L) else 0. for f in fs] for j in range(s.A)] for q,L in s.LL]),dtype=F32,device=dev)
    def draws(s,M=512,F=16,seed=0,agent=False):
        g=torch.Generator().manual_seed(seed); an=lambda *z:(lambda e:torch.cat([e,-e],1))(torch.randn(z[0],z[1]//2,*z[2:],generator=g)).to(dev)
        s.Z=(an(s.nq,M,s.K),an(s.nr,M,s.K),an(s.n,F,s.A),an(s.nr,M,s.A*s.K).reshape(s.nr,M,s.A,s.K) if agent else None); s.M=M
P0=dict(k1=1.4,c1=1.4,k2=.9,c2=1.1,tau=.5,b=0.,gain=0.,sQ=0.,sR=0.,sF=0.,sA=0.,**{f'x{i}':0. for i in range(8)}); ST=dict(sQ=.8,sR=.7,sF=.8,sA=.6,b=.1,gain=.1)
def loglik(d,p):
    """p: dict of scalars, or of tensors indexed by group; returns log marginal likelihood per question"""
    v=lambda n:(p[n][d.g] if torch.is_tensor(p[n]) and p[n].ndim else (p[n]*torch.ones(d.n,device=dev) if torch.is_tensor(p[n]) else torch.full((d.n,),float(p[n]),device=dev)))
    r1=d.t==0; k=torch.where(r1,v('k1'),v('k2')); c=torch.where(r1,v('c1'),v('c2')); base=k[:,None,None]*d.own+c[:,None,None]*d.pe+(v('tau')[:,None]*d.gd+v('b')[:,None]*d.f0+v('gain')[:,None]*d.gain)[:,None]
    if d.X is not None:
        for i in range(d.X.shape[2]): base=base+(v(f'x{i}')[:,None]*d.X[...,i])[:,None]
    ZQ,ZR,ZF,ZA=d.Z; ix=d.o[:,None].expand(-1,d.M,-1); on=lambda n:torch.is_tensor(p[n]) or p[n]!=0; u=base[:,None,None]   # S,1,1,4ag,4opt
    if on('sQ'): u=u+(v('sQ')[:,None,None]*ZQ[d.q].gather(2,ix))[:,:,None,None]
    if on('sR'): u=u+(v('sR')[:,None,None]*ZR[d.run].gather(2,ix))[:,:,None,None]
    if on('sA'): u=u+(v('sA')[:,None,None,None]*ZA[d.run].gather(3,d.o[:,None,None].expand(-1,d.M,d.A,-1)))[:,:,None]
    if on('sF'): u=u+(v('sF')[:,None,None]*ZF)[:,None,:,None]
    u=u.masked_fill(~d.m[:,None,None,None],-1e4); l=u.gather(-1,d.y[:,None,None,:,None].expand(*u.shape[:3],d.A,1))[...,0]-torch.logsumexp(u,-1); l=(l*d.ok[:,None,None]).sum(-1); l=torch.logsumexp(l,2)-np.log(l.shape[2]); l=l.expand(-1,d.M)
    S=torch.zeros(d.nq,d.M,device=dev).index_add(0,d.q,l); return torch.logsumexp(S,1)-np.log(d.M)
def fit(d,free,w=None,init=None,groups=(),ng=1,l2=.002,it=25):
    """free: names; groups: names fitted per group"""
    x=[torch.tensor(((init or {}).get(n,ST.get(n,P0[n])) if n not in groups else np.ones(ng)*np.array((init or {}).get(n,ST.get(n,P0[n])))),dtype=F32,device=dev,requires_grad=True) for n in free]; w=torch.ones(d.nq,device=dev) if w is None else torch.tensor(w,dtype=F32,device=dev); N=float((torch.tensor(d.na,dtype=F32,device=dev)*w).sum())/4
    o=torch.optim.LBFGS(x,max_iter=it,tolerance_grad=1e-4,tolerance_change=1e-6,line_search_fn='strong_wolfe')
    def cl(): o.zero_grad(); L=-(loglik(d,{**P0,**{n:z for n,z in zip(free,x)}})*w).sum()/N+l2*sum((z**2).sum() for z in x); L.backward(); return L
    o.step(cl); return {n:(np.abs(z.detach().cpu().numpy()) if n[0]=='s' else z.detach().cpu().numpy()).round(3).tolist() for n,z in zip(free,x)}
def ten(p): return {**P0,**{n:torch.tensor(z,dtype=F32,device=dev) for n,z in p.items()}}
def cv(d,free,folds=8,seed=1,**k):
    """held-out loss per question + jackknife standard errors"""
    f=np.random.default_rng(seed).permutation(d.nq)%folds; p=fit(d,free,**k); e=np.zeros(d.nq); J=[]
    for h in range(folds):
        q=fit(d,free,w=(f!=h).astype(float),init=p,**k); J.append(q)
        with torch.no_grad(): e[f==h]=-loglik(d,ten(q)).cpu().numpy()[f==h]
    se={n:np.sqrt((folds-1)/folds*((np.array([j[n] for j in J])-np.mean([j[n] for j in J],0))**2).sum(0)).round(2).tolist() for n in p}; return p,se,e
def cmp(d,e0,e1,seed=0):
    x=e0-e1; J=np.random.default_rng(seed).integers(0,d.nq,(4000,d.nq)); b=x[J].sum(1)/d.na[J].sum(1); return '%+.4f [%+.4f, %+.4f]'%(x.sum()/d.na.sum(),*np.percentile(b,[2.5,97.5]))
def simulate(D,gold,p,rng,T=5,reps=1):
    p={**P0,**p}; out=[]
    for r in range(reps):
        zq={}
        for w in D:
            pp={n:(v[w.get('grp',0)] if isinstance(v,(list,np.ndarray)) else v) for n,v in p.items()}; O=sorted(set(w['H'][0])); n=len(O); z=zq.setdefault(w['q'],{}); ls=np.array([pp['sQ']*z.setdefault(o,rng.normal())+pp['tau']*(o==gold.get(w['q'])) for o in O])+pp['sR']*rng.normal(size=n); za=pp['sA']*rng.normal(size=(len(w['H'][0]),n)); H=[[O.index(x) for x in w['H'][0]]]; f=np.bincount(H[0],minlength=n)
            for t in range(T):
                a=np.array(H[-1])
                if len(set(H[-1]))==1: H.append(list(H[-1])); continue
                on=np.eye(n)[a]; c=on.sum(0); k,cc=(pp['k1'],pp['c1']) if t==0 else (pp['k2'],pp['c2']); gn=c-np.bincount(H[-2],minlength=n) if t else 0
                u=np.where(c>0,k*on+cc*(c-on)+ls+za+pp['sF']*rng.normal(size=n)+(pp['b']*f if t else 0)+pp['gain']*gn,-1e9); H.append((u+rng.gumbel(size=u.shape)).argmax(1).tolist())
            out.append({**w,'H':[[O[i] for i in h] for h in H]})
    return out
def momentum(D,gold,ns=0):
    """weight of net votes gained last round, later rounds, plain votes model"""
    d=Data(D,gold,skip0=True); d.draws(2,2); p=fit(d,['k2','c2','gain'],l2=1e-4); 
    if not ns: return p['gain']
    r=np.random.default_rng(0); b=[fit(d,['k2','c2','gain'],w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,l2=1e-4)['gain'] for _ in range(ns)]; return p['gain'],*np.percentile(b,[2.5,97.5]).round(2)
def load(M):
    import json,os; A=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/../laws18_20261231/all.json')); return [w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)],A['gold']
