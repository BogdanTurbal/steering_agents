"""How much is one extra vote worth as evidence, and how much do agents react to it? Same scale (log-odds). All first-round, 4 agents.
Evidence: right answer among proposed ones, P(o right) ~ softmax(b*votes) on first answers. Reaction: agent's next answer ~ softmax(k*own + c*peers)."""
import json,collections,numpy as np; from common import *
A=json.load(open('all.json')); G=A['gold']; sc=json.load(open('samples.json')); rng=np.random.default_rng(0); K=6
def mk(rows):
    X=np.zeros((len(rows),K,2)); y=np.zeros((len(rows),K)); m=np.zeros((len(rows),K)); q=[]
    for a,(q_,R,j) in enumerate(rows): X[a,:len(R)]=R; m[a,:len(R)]=1; y[a,j]=1; q.append(q_)
    return dict(X=X,y=y,m=m,q=np.array(q))
def evid(items):
    r=[]
    for q,l in items:
        c=collections.Counter(l); O=list(c)
        if len(O)>1 and G[q] in c and len(O)<=K: r.append((q,[[c[o],0] for o in O],O.index(G[q])))
    return mk(r)
def react(D):
    r=[]
    for w in D:
        a,b=w['H'][0],w['H'][1]
        if None in a or len(set(a))==1: continue
        O=sorted(set(a))
        for i in range(4):
            if b[i] in O: r.append((w['q'],[[sum(a[j]==o for j in range(4) if j!=i),float(a[i]==o)] for o in O],O.index(b[i])))
    return mk(r)
def est(d,f,p0,B=150):
    al=np.arange(len(d['q'])); p=fit(f,p0,d,al,tries=1); u=np.unique(d['q']); ix={z:np.where(d['q']==z)[0] for z in u}; bs=[fit(f,p,d,np.concatenate([ix[z] for z in rng.choice(u,len(u))]),tries=1) for _ in range(B)]; return p,np.array(bs)
one=lambda p,X:p[0]*X[...,0]; two=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]; sh=lambda b:'%.2f [%.2f, %.2f]'%(np.median(b),*np.percentile(b,[2.5,97.5]))
for M in('Qwen4','Qwen3.8'):
    it=[(w['q'],w['l']) for w in A['first']] if M=='Qwen4' else [(q,[v[i] for i in rng.permutation(len(v))[:4]]) for q,v in sc.items() for _ in range(10)]
    D=[w for w in A['deb'] if w['model']==M and w['plain']]; e,be=est(evid(it),one,[.3]); r,br=est(react(D),two,[1.,1.]); print(f'{M}: evidence per vote {sh(be[:,0])} | reaction per peer {sh(br[:,0])} | weight on own answer {sh(br[:,1])} | reaction / evidence {sh(br[:,0]/np.maximum(be[:,0],.02))}',flush=True)
