"""Do the movement laws hold for 1-5 scores in code review? Next score ~ softmax over 1..5. Fits on 5 folds by program; then simulate from real round-1 scores of held-out programs."""
import json,glob,collections,numpy as np
from scipy.optimize import minimize
R='../../results/deltaai/runs/'; rng=np.random.default_rng(0); RO=['correctness','optimality','readability','security','fifth']
def load(d):
    g=collections.defaultdict(dict); odd=0
    for f in glob.glob(R+d+'/coding/records*.jsonl'):
        for l in open(f):
            x=json.loads(l)
            if x['phase']!='review' or not isinstance(x.get('parsed'),dict): continue
            v=x['parsed'].get('score')
            if isinstance(v,(int,float)): odd+=v!=round(v) or not 1<=v<=5; g[x['run']][(x['t'],x['agent'])]=int(np.clip(round(v),1,5))-1
    return g,odd
def vo(own,pe,r): return np.stack([np.eye(5)[own],np.eye(5)[pe].sum(0)],1)
def feat(kind,own,pe,r,roles):
    s=np.arange(5); o=np.eye(5)[own]; c=np.eye(5)[pe].sum(0); lo=c*(s<own); hi=c*(s>own); eq=c*(s==own); mu=np.mean(pe); sev=(s-2)/2.; per=np.stack([sev*(r==q) for q in roles],1)
    if kind=='averaging': return np.stack([-(s-own)**2.,-(s-mu)**2],1)
    if kind=='votes': return np.stack([o,c],1)
    if kind=='votes + drift': return np.stack([o,c,sev],1)
    if kind=='votes, lower/higher peers': return np.stack([o,eq,lo,hi],1)
    if kind=='votes + role pull': return np.c_[o,c,per]
    if kind=='votes + averaging': return np.stack([o,c,-(s-mu)**2],1)
KS=['averaging','votes','votes + drift','votes, lower/higher peers','votes + averaging','votes + role pull']
def ft(X,y):
    def f(p): u=X@p; u=u-u.max(1,keepdims=True); e=np.exp(u); s=e.sum(1); P=e/s[:,None]; r=np.arange(len(y)); return -(u[r,y]-np.log(s)).mean()+.001*p@p,-(X[r,y]-(P[...,None]*X).sum(1)).mean(0)+.002*p
    return minimize(f,np.zeros(X.shape[2]),jac=True,method='BFGS').x
def nl(X,y,p): u=X@p; u=u-u.max(1,keepdims=True); return -(u[np.arange(len(y)),y]-np.log(np.exp(u).sum(1)))
for d in ('neutral100_secall_20261130_005058','neutral100_secpers_20261130_005944','r10_taint_secall_p5_20261130_183034','r10_taint_secpers_p5_20261130_183034','scp_vuln_secall_p5_20261130_215541'):
    g,odd=load(d); roles=[a for a in RO if any(a in {k[1] for k in v} for v in g.values())]; Tm=5; G=[k for k,v in g.items() if all((t,a) in v for t in range(1,Tm+1) for a in roles)]; prog=np.array([k.split('#')[0] for k in G]); u=np.unique(prog); fo=dict(zip(u,rng.permutation(len(u))%5)); row=[]
    for k in G:
        for t in range(1,Tm):
            z=[g[k][(t,a)] for a in roles]
            if len(set(z))==1: continue
            for i,a in enumerate(roles): row.append((k,fo[k.split('#')[0]],z[i],z[:i]+z[i+1:],a,g[k][(t+1,a)]))
    y=np.array([r[5] for r in row]); f=np.array([r[1] for r in row]); pq=np.array([r[0].split('#')[0] for r in row]); E={}; PR={}; full={}
    for kd in KS:
        X=np.array([feat(kd,r[2],r[3],r[4],roles) for r in row]); e=np.zeros(len(y)); PR[kd]={}
        for h in range(5): PR[kd][h]=ft(X[f!=h],y[f!=h]); e[f==h]=nl(X[f==h],y[f==h],PR[kd][h])
        E[kd]=e; full[kd]=ft(X,y)
    uu,ix=np.unique(pq,return_inverse=True); I=rng.integers(0,len(uu),(4000,len(uu))); cn=np.bincount(ix); ci=lambda e:(lambda s:'%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(s[I].sum(1)/cn[I].sum(1),[2.5,97.5])))(np.bincount(ix,e))
    print(f'\n== {d[:22]}: {len(G)} panels, {len(row)} moves in non-unanimous rounds, {len(uu)} programs, non-integer or out-of-range scores {odd}'); 
    for kd in KS: print(f'  {kd:27s} error {E[kd].mean():.3f} | better than votes {ci(E["votes"]-E[kd])} | weights {full[kd].round(2).tolist()}')
    real=np.array([[[g[k][(t,a)] for a in roles] for t in range(1,Tm+1)] for k in G]); print('  spread by round: real',real.std(2).mean(0).round(2).tolist(),'| mean score',(real.mean((0,2))+1).round(2).tolist())
    for kd in ('averaging','votes','votes + role pull'):
        out=np.zeros((20,len(G),Tm,len(roles)),int)
        for a,k in enumerate(G):
            p=PR[kd][fo[k.split('#')[0]]]
            for b in range(20):
                z=real[a,0].tolist(); out[b,a,0]=z
                for t in range(1,Tm):
                    if len(set(z))>1: U=[feat(kd,z[i],z[:i]+z[i+1:],r,roles)@p for i,r in enumerate(roles)]; z=[int((v+rng.gumbel(size=5)).argmax()) for v in U]
                    out[b,a,t]=z
        print(f'     simulated, {kd:18s}',out.std(3).mean((0,1)).round(2).tolist(),'| mean score',(out.mean((0,1,3))+1).round(2).tolist(),flush=True)
