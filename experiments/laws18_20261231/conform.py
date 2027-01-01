"""What does overreaction cost the panel? Fit next answer ~ softmax(k*own + c*peers + tau*right) on round 1 (tau = unexplained pull to the right answer).
Then change only the reaction c (tau fixed), run T rounds from real first answers, and decide by plain vote or by the best possible reading of the votes."""
import json,collections,sys,numpy as np; from common import *
A=json.load(open('all.json')); G=A['gold']; K=6; rng=np.random.default_rng(0)
def rows(D,ts):
    r=[]
    for w in D:
        for t in range(len(w['H'])-1):
            if (t>0)!=ts: continue
            a,b=w['H'][t],w['H'][t+1]
            if None in a or len(set(a))==1: continue
            O=sorted(set(a))
            for i in range(4):
                if b[i] in O: r.append((w['q'],[[sum(a[j]==o for j in range(4) if j!=i),float(a[i]==o),float(o==G[w['q']])] for o in O],O.index(b[i])))
    X=np.zeros((len(r),K,3)); y=np.zeros((len(r),K)); m=np.zeros((len(r),K))
    for z,(q,R,j) in enumerate(r): X[z,:len(R)]=R; m[z,:len(R)]=1; y[z,j]=1
    return dict(X=X,y=y,m=m,q=np.array([z[0] for z in r]))
f=lambda p,X:p[0]*X[...,1]+p[1]*X[...,0]+p[2]*X[...,2]
def ci(d,p,B=100):
    u=np.unique(d['q']); ix={z:np.where(d['q']==z)[0] for z in u}; b=np.array([fit(f,p,d,np.concatenate([ix[z] for z in rng.choice(u,len(u))]),tries=1) for _ in range(B)]); return ' '.join('%s %.2f [%.2f, %.2f]'%(n,p[i],*np.percentile(b[:,i],[2.5,97.5])) for i,n in enumerate(('own','peers','tau')))
def sim(W,p1,p2,T,N=400,read='vote'):
    n=len(W); O=[sorted(set(w)) for w,_ in W]; S=np.repeat(np.array([[O[a].index(x) for x in w] for a,(w,_) in enumerate(W)])[:,None],N,1); g=np.array([O[a].index(gg) if gg in O[a] else -1 for a,(_,gg) in enumerate(W)]); M=np.array([[k<len(o) for k in range(4)] for o in O])[:,None]; S0=S.copy()
    for t in range(T):
        k,c,ta=p1 if t==0 else p2; H=(S[...,None]==np.arange(4)); cnt=H.sum(2); Z=np.zeros_like(S)
        for i in range(4): u=k*H[:,:,i]+c*(cnt-H[:,:,i])+ta*(np.arange(4)==g[:,None,None]); u=np.where(M,u,-1e9); Z[:,:,i]=(u+rng.gumbel(size=u.shape)).argmax(2)
        S=Z
    cnt=(S[...,None]==np.arange(4)).sum(2); v=cnt+1e-3*(S0[...,None]==np.arange(4)).sum(2); top=v>=v.max(2,keepdims=True)-1e-9; ac=np.where(g[:,None]>=0,np.take_along_axis(top,np.maximum(g,0)[:,None,None],2)[...,0]/top.sum(2),0); un=(cnt.max(2)==4).mean(); return ac.mean(),un
for M in('Qwen4','Qwen3.8'):
    D=[w for w in A['deb'] if w['model']==M and w['plain']]; d1,d2=rows(D,False),rows(D,True); p1=fit(f,[1.,1.,.3],d1,np.arange(len(d1['q'])),tries=1); p2=fit(f,[1.,1.,.3],d2,np.arange(len(d2['q'])),tries=1); print(f'\n{M} round 1: {ci(d1,p1)}\n{M} later:   {ci(d2,p2)}',flush=True)
    W=[(w['H'][0],G[w['q']]) for w in D if None not in w['H'][0] and len(set(w['H'][0]))>1]; vote=np.mean([(lambda c,g:(c.get(g,0)==max(c.values()))/sum(x==max(c.values()) for x in c.values()))(collections.Counter(a),g) for a,g in W]); print(f'  first vote {vote:.3f}, {len(W)} splits. Simulated accuracy (share of panels unanimous):')
    for s in(0,.1,.25,.5,1,1.5): r=[sim(W,(p1[0],p1[1]*s,p1[2]),(p2[0],p2[1]*s,p2[2]),T) for T in(1,5,20)]; print(f'  reaction x{s:<4}: '+' | '.join(f'{T} rounds {a:.3f} ({u:.0%})' for T,(a,u) in zip((1,5,20),r)),flush=True)
