"""Do effects we never put in appear by themselves? Simulate debates from the fitted hidden-field model (no momentum, no memory, no inertia terms) starting from the real first answers,
then measure the same effects on simulated and real debates. Control: same model with the hidden pull redrawn every round and agent (nothing shared)."""
import json,sys,collections,numpy as np; from common import *
A=json.load(open('all.json')); G=A['gold']; rng=np.random.default_rng(0)
PR={'Qwen4':(1.92,1.79,1.34,1.17,.83,1.19),'Qwen3.8':(1.49,1.42,.91,1.03,.83,1.46)}; PI={'Qwen4':(1.42,1.34,1.16,1.02,.56,0),'Qwen3.8':(1.16,1.11,.79,.89,.39,0)}
def simulate(D,P,rep):
    out=[]; E={}
    for r in range(rep):
        for w in D:
            k1,c1,k2,c2,ta,s=P[w['model']]; O=sorted(set(w['H'][0])); g=G[w['q']]; key=(w['q'],r); f=E.setdefault(key,{})
            e=np.array([f.setdefault(o,s*rng.normal())+ta*(o==g) for o in O]); H=[[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a=np.array(H[-1]); k,c=(k1,c1) if t==0 else (k2,c2); on=np.eye(len(O))[a]; u=np.where(on.sum(0)>0,k*on+c*(on.sum(0)-on)+e,-1e9); H.append((u+rng.gumbel(size=u.shape)).argmax(1).tolist() if len(set(H[-1]))>1 else list(H[-1]))
            out.append(dict(q=w['q'],H=[[O[i] for i in h] for h in H]))
    return out
def feats(D):
    R=[]
    for w in D:
        H=w['H']
        for t in range(1,len(H)-1):
            a,b,p=H[t],H[t+1],H[t-1]
            if None in a or None in b or len(set(a))==1: continue
            O=sorted(set(a))
            for i in range(4):
                if b[i] not in O: continue
                held=0
                for u in range(t-1,-1,-1):
                    if H[u][i]==a[i]: held+=1
                    else: break
                R.append((w['q'],[[a[i]==o,sum(a[j]==o for j in range(4) if j!=i),a.count(o)-p.count(o),H[0].count(o),held*(a[i]==o),H[0][i]==o] for o in O],O.index(b[i])))
    X=np.zeros((len(R),5,6)); y=np.zeros((len(R),5)); m=np.zeros((len(R),5))
    for z,(q,f,j) in enumerate(R): X[z,:len(f)]=f; m[z,:len(f)]=1; y[z,j]=1
    return dict(X=X,y=y,m=m,q=np.array([r[0] for r in R]))
ef={'momentum':2,'first-round votes':3,'inertia of an agent':4,'anchor to own first':5}
def measure(D,boot_n=0):
    d=feats(D); al=np.arange(len(d['q'])); r={}
    for n,c in ef.items():
        s=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]+p[2]*X[...,c]; p=fit(s,[1.,1.,0.],d,al,tries=1); r[n]=[p[2]]
        if boot_n:
            u=np.unique(d['q']); ix={z:np.where(d['q']==z)[0] for z in u}; b=[fit(s,p,d,np.concatenate([ix[z] for z in rng.choice(u,len(u))]),tries=1)[2] for _ in range(boot_n)]; r[n]+=list(np.percentile(b,[2.5,97.5]))
    H=[(w['H']+[w['H'][-1]]*6)[:6] for w in D]; r['agree']=[np.mean([sum(h[t][i]==h[t][j] for i in range(4) for j in range(i))/6 for h in H]) for t in range(6)]; r['change']=[np.mean([h[t][i]!=h[t+1][i] for h in H for i in range(4)]) for t in range(5)]; return r
for M in('Qwen4','Qwen3.8'):
    D=[w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]; a=measure(D,60); b=measure(simulate(D,PR,8)); c=measure(simulate(D,PI,8)); print(f'\n{M}, {len(D)} splits, later rounds')
    for n in ef: print(f'  {n:22s} real {a[n][0]:+.2f} [{a[n][1]:+.2f}, {a[n][2]:+.2f}] | hidden-field model {b[n][0]:+.2f} | independent model {c[n][0]:+.2f}')
    for n in('agree','change'): print(f'  {n:22s} real {np.round(a[n],2).tolist()} | field {np.round(b[n],2).tolist()} | independent {np.round(c[n],2).tolist()}')
