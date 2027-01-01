"""Which effects from the papers show up in movement? Each is added alone to own+peers (separate numbers for round 1 and later). Later rounds only. Fitted on parts 0+1, tested on part 2."""
import json,collections,numpy as np; from common import *
d=load('move'); lt=d['X'][:,:,3].max(1)>0; d={k:(v[lt] if len(v)==len(lt) else v) for k,v in d.items()}; tr=np.where(d['part']<2)[0]; te=np.where(d['part']==2)[0]; q=d['q'][te]; N=list(d['names']); g=lambda X,n:X[...,N.index(n)]
b=lambda p,X:p[0]*g(X,'own')+p[1]*g(X,'peers'); F={'inertia: longer held, harder to move':lambda X:g(X,'held'),'anchor: pull back to own first answer':lambda X:g(X,'mine0'),'group memory: first-round votes still count':lambda X:g(X,'first'),'momentum: follow the answer that is growing':lambda X:g(X,'gain'),'super-additive pressure (peers squared)':lambda X:g(X,'peers')**2,'fatigue: pressure changes with the round':lambda X:g(X,'peers')*(g(X,'round')-1)}
p0=fit(b,[1.,1.],d,tr); e0=nll(b(p0,d['X'][te].astype(float)),d,te); print(f'own + peers: error {e0.mean():.4f}, {len(te)} choices, {len(set(q))} questions')
fs=lambda p,X:b(p,X)+sum(p[2+i]*f(X) for i,f in enumerate(F.values()))
for n,f in F.items():
    s=lambda p,X:b(p,X)+p[2]*f(X); p=fit(s,[1.,1.,0.],d,tr); e=nll(s(p,d['X'][te].astype(float)),d,te); print(f'  + {n:44s} weight {p[2]:+.2f} | gain {boot(e0-e,q)}')
p=fit(fs,[1.,1.]+[0.]*len(F),d,tr); e=nll(fs(p,d['X'][te].astype(float)),d,te); print('  all together                                   weights',p.round(2),'| gain',boot(e0-e,q))
A=json.load(open('all.json')); ag=lambda h:sum(h[i]==h[j] for i in range(4) for j in range(i))/6
for M in('Qwen4','Qwen3.8'):
    D=[w['H'] for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1]; D=[h+[h[-1]]*(6-len(h)) for h in D if len(h)==6 or len(set(h[-1]))==1]
    print(M,len(D),'splits | conformity, pairs that agree by round:',[round(float(np.mean([ag(h[t]) for h in D])),2) for t in range(6)],'| inertia, agents changing per round:',[round(float(np.mean([h[t][i]!=h[t+1][i] for h in D for i in range(4)])),2) for t in range(5)])
