"""Moves the formula cannot make: leaving a unanimous vote, or naming an answer nobody holds now. Then: does adding them at their measured rate fix late changes and momentum?"""
from pm import *; from runs import *
import json; A=json.load(open('../laws18_20261231/all.json'))['deb']; D3,G=load('Qwen3.8'); D4,_=load('Qwen4')
allq={'Qwen3.8':[w for w in A if w['model']=='Qwen3.8' and w['plain'] and None not in w['H'][0]],'Qwen4':[w for w in A if w['model']=='Qwen4' and w['plain'] and None not in w['H'][0]]}
FIT={'Qwen3.8':dict(k1=1.44,c1=1.42,k2=.88,c2=1.21,tau=.67,sQ=1.24,sF=.79),'Qwen4':dict(k1=2.12,c1=1.88,k2=1.31,c2=1.24,tau=.82,sQ=1.11,sF=.68)}
ch=lambda D:np.round([np.mean([np.mean([a!=b for a,b in zip(w['H'][t],w['H'][t+1])]) for w in D if len(w['H'])>t+1]) for t in range(5)],3).tolist()
def sim(D,p,e1,e2,seed,reps=8):
    rng=np.random.default_rng(seed); out=[]
    for _ in range(reps):
        zq={}
        for w in D:
            O=sorted(set(w['H'][0])); O=O+[x for x in 'ABCDEFGHIJ' if x not in O]; n=len(O); z=zq.setdefault(w['q'],{}); s=np.array([p['sQ']*z.setdefault(o,rng.normal())+p['tau']*(o==G.get(w['q'])) for o in O]); H=[[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a=np.array(H[-1]); on=np.eye(n)[a]; c=on.sum(0); k,cc=(p['k1'],p['c1']) if t==0 else (p['k2'],p['c2']); u=np.where(c>0,k*on+cc*(c-on)+s+p['sF']*rng.normal(size=n),-1e9); b=(u+rng.gumbel(size=u.shape)).argmax(1); r=e1 if len(set(a))==1 else e2; seen=sorted({x for h in H for x in h})
                for i in range(len(b)):
                    if rng.random()<r: b[i]=rng.choice(seen) if (len(seen)>1 and rng.random()<BK) else rng.integers(n)
                H.append(b.tolist())
            out.append({**w,'H':[[O[i] for i in x] for x in H]})
    return out
for M,D in(('Qwen3.8',D3),('Qwen4',D4)):
    un=[];off=[];back=[]; early=[]
    for w in allq[M]:
        H=w['H']
        for t in range(1,len(H)-1):
            a,b=H[t],H[t+1]
            if None in a: continue
            for x in b:
                if x is None: continue
                (un if len(set(a))==1 else off).append(x not in a)
                if x not in a: back.append(any(x in h for h in H[:t]))
        if len(H)>1 and len(set(H[0]))==1: early+=[x!=H[0][0] for x in H[1] if x]
    BK=np.mean(back); e1,e2=np.mean(un),np.mean(off); print(f'\n{M}: agent leaves a unanimous vote {e1:.4f} of the time (n={len(un)}; in round 1 {np.mean(early):.4f}), names an answer nobody holds in a split {e2:.4f} (n={len(off)}); {BK:.2f} of these were held earlier in the debate')
    full=[w for w in D if len(w['H'])==6]; print('  real      changes',ch(full),f'momentum {momentum(full,G,40)[0]:.2f}',[float(x) for x in momentum(full,G,40)[1:]])
    for n,x in(('formula',(0,0)),('with slips',(e1,e2))): S=[sim(full,FIT[M],*x,s) for s in(0,1,2)]; print(f'  {n:10s}changes',np.mean([ch(s) for s in S],0).round(3).tolist(),'momentum',[round(momentum(s,G),2) for s in S],flush=True)
