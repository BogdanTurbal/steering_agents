import json,numpy as np; from common import *; exec(open('causal_io.py').read())
N={**r0,**load(b+'debate.jsonl',b+'solo.jsonl')}; R=[]; f=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]+p[2]*X[...,2]
for q in {k.split('|')[1] for k in N if k.startswith('r0|')}:
    a=[N.get(f'r0|{q}|a{i}') for i in range(1,5)]
    if None in a or len(set(a))==1: continue
    O=sorted(set(a))
    for i in range(4):
        d,l=N.get(f'{q}#t0|2|rev:debate|a{i+1}'),lab.get(f'{q}#t0|2|rev:labels|a{i+1}')
        if d in O and l in O: R.append((q,[[a[i]==o,sum(a[j]==o for j in range(4) if j!=i),o==gold[q]] for o in O],O.index(l),O.index(d)))
n=len(R); X=np.zeros((n,4,3)); m=np.zeros((n,4)); y=np.zeros((2,n,4)); q=np.array([r[0] for r in R])
for z,(_,g,s,d) in enumerate(R): X[z,:len(g)]=g; m[z,:len(g)]=1; y[0,z,s]=1; y[1,z,d]=1
D=[dict(X=X,y=y[k],m=m) for k in(0,1)]; p=[fit(f,[1.,1.,.3],d,np.arange(n),tries=1) for d in D]; u=np.unique(q); ix={z:np.where(q==z)[0] for z in u}; B=[]
for _ in range(300): i=np.concatenate([ix[z] for z in rng.choice(u,len(u))]); B.append(fit(f,p[1],D[1],i,tries=1)-fit(f,p[0],D[0],i,tries=1))
B=np.array(B); print(n,'agents',len(u),'questions; effect of adding arguments:')
for j,k in enumerate(('own answer','each peer','right answer')): print(f'  {k:13s} votes only {p[0][j]:.2f}, with arguments {p[1][j]:.2f}, effect {p[1][j]-p[0][j]:+.2f} [{np.percentile(B[:,j],2.5):+.2f}, {np.percentile(B[:,j],97.5):+.2f}]')
