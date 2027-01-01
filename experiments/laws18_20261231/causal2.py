"""Replicate causal.py per question set, and with arguments hidden (labels only)."""
import json,numpy as np; from common import *
E='../'; gold={}; rng=np.random.default_rng(0)
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
def load(*f):
    d={}
    for p in f:
        for l in open(E+p): r=json.loads(l); d[r['key']]=(r.get('parsed') or {}).get('label')
    return d
b='split155_20261230/'; r0=load('recognition_qwen4_20261230/records.jsonl'); lab=load(b+'labels.jsonl'); print('labels keys',list(lab)[:2])
SETS={'set 1 (155 q)':({**r0,**load(b+'debate.jsonl',b+'solo.jsonl')},'rev:debate'),'set 1, arguments hidden':({**r0,**load(b+'solo.jsonl'),**lab},[k.split('|')[2] for k in lab if '|2|' in k][0]),'set 2 (3-1 only)':(load('confirm31_20261230/records.jsonl'),'rev:debate'),'set 3':(load('validate11_20261231/records.jsonl'),'rev:debate')}
f=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]+p[2]*X[...,2]
for nm,(N,ph) in SETS.items():
    R=[]
    for q in {k.split('|')[1] for k in N if k.startswith('r0|')}:
        a=[N.get(f'r0|{q}|a{i}') for i in range(1,5)]
        if None in a or len(set(a))==1: continue
        O=sorted(set(a))
        for i in range(4):
            s,d=N.get(f'{q}#t0|2|rev:solo|a{i+1}'),N.get(f'{q}#t0|2|{ph}|a{i+1}')
            if s in O and d in O: R.append((q,[[a[i]==o,sum(a[j]==o for j in range(4) if j!=i),o==gold[q]] for o in O],O.index(s),O.index(d)))
    n=len(R); X=np.zeros((n,4,3)); m=np.zeros((n,4)); y=np.zeros((2,n,4)); q=np.array([r[0] for r in R])
    for z,(_,g,s,d) in enumerate(R): X[z,:len(g)]=g; m[z,:len(g)]=1; y[0,z,s]=1; y[1,z,d]=1
    D=[dict(X=X,y=y[k],m=m) for k in(0,1)]; p=[fit(f,[1.,1.,.3],d,np.arange(n),tries=1) for d in D]; u=np.unique(q); ix={z:np.where(q==z)[0] for z in u}; B=[]
    for _ in range(80): i=np.concatenate([ix[z] for z in rng.choice(u,len(u))]); B.append(fit(f,p[1],D[1],i,tries=1)-fit(f,p[0],D[0],i,tries=1))
    B=np.array(B); print(f'{nm:26s} n={n:4d} change: '+' | '.join('%s %+.2f [%+.2f, %+.2f]'%(k,p[1][j]-p[0][j],*np.percentile(B[:,j],[2.5,97.5])) for j,k in enumerate(('own','peer','right')))+f' | own+peer {np.mean(B[:,0]+B[:,1]):+.2f} [{np.percentile(B[:,0]+B[:,1],2.5):+.2f}, {np.percentile(B[:,0]+B[:,1],97.5):+.2f}]',flush=True)
