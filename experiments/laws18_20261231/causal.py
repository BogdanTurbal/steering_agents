"""How much conformity is real pressure? Same Qwen4 agents, same first answers: (a) re-check alone, peers invisible; (b) debate round 1, peers visible. Next answer ~ softmax(own + J*peers)."""
import json,collections,numpy as np; from common import *
A=json.load(open('all.json')); G=A['gold']; rng=np.random.default_rng(0); R=[]
for w in A['firm']:
    if not w['h1'] or len(set(w['l0']))==1: continue
    O=sorted(set(w['l0']))
    for i in range(4):
        if w['s'][i] in O and w['h1'][i] in O: R.append((w['q'],[[w['l0'][i]==o,sum(w['l0'][j]==o for j in range(4) if j!=i),o==G[w['q']]] for o in O],O.index(w['s'][i]),O.index(w['h1'][i])))
n=len(R); X=np.zeros((n,4,3)); m=np.zeros((n,4)); ys=np.zeros((n,4)); yd=np.zeros((n,4)); q=np.array([r[0] for r in R])
for z,(_,f,a,b) in enumerate(R): X[z,:len(f)]=f; m[z,:len(f)]=1; ys[z,a]=1; yd[z,b]=1
S,D=dict(X=X,y=ys,m=m),dict(X=X,y=yd,m=m); f=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]+p[2]*X[...,2]; al=np.arange(n); ps,pd=fit(f,[1.,1.,.3],S,al,tries=1),fit(f,[1.,1.,.3],D,al,tries=1); u=np.unique(q); ix={z:np.where(q==z)[0] for z in u}; B=[]
for _ in range(200): i=np.concatenate([ix[z] for z in rng.choice(u,len(u))]); B.append(np.r_[fit(f,ps,S,i,tries=1),fit(f,pd,D,i,tries=1)])
B=np.array(B); c=lambda b:'[%.2f, %.2f]'%tuple(np.percentile(b,[2.5,97.5])); print(n,'agents',len(u),'questions')
for k,nm in enumerate(('own answer','each peer','right answer')): print(f'  {nm:13s} alone {ps[k]:.2f} {c(B[:,k])} | in debate {pd[k]:.2f} {c(B[:,3+k])} | difference {pd[k]-ps[k]:+.2f} {c(B[:,3+k]-B[:,k])}')
print('  share of "conformity" already there without seeing peers: %.0f%% %s'%(100*ps[1]/pd[1],c(100*B[:,1]/B[:,4])))
own=X[...,0]; pe=(X[...,1]*own).sum(1); ks,kd=(ys*own).sum(1),(yd*own).sum(1); tos=(ys*(X[...,1]==X[...,1].max(1,keepdims=True))).sum(1)
for k in range(3): i=pe==k; print(f'  {k} peers agree (n={i.sum()}): keeps answer alone {ks[i].mean():.2f}, in debate {kd[i].mean():.2f}')
sw=(ks==0)&(kd==0); print('  agents that move both times: same new answer %.0f%% of %d'%(100*(ys[sw].argmax(1)==yd[sw].argmax(1)).mean(),sw.sum()))
