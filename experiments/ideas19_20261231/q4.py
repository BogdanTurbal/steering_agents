"""Gemini ideas on Q4: do arguments loosen wrong answers more than right ones, or simply shrink all weights? Same 155 questions, votes only vs with arguments, round 1."""
import json,sys,numpy as np; from scipy.optimize import minimize
exec(open('../laws18_20261231/causal_io.py').read().replace("E='../'","E='../'")); rng=np.random.default_rng(0); N={**r0,**load(b+'debate.jsonl',b+'solo.jsonl')}; row=[]
for q in {k.split('|')[1] for k in r0 if k.startswith('r0|')}:
    a=[N.get(f'r0|{q}|a{i}') for i in range(1,5)]
    if None in a or len(set(a))==1: continue
    O=sorted(set(a))
    for i in range(4):
        for arg,src,ph in((1,N,'rev:debate'),(0,lab,'rev:labels')):
            d=src.get(f'{q}#t0|2|{ph}|a{i+1}')
            if d in O: row.append((q,arg,a[i]==gold[q],[[a[i]==o,sum(a[j]==o for j in range(4) if j!=i),o==gold[q]] for o in O],O.index(d),d==a[i]))
n=len(row); X=np.zeros((n,4,3)); M=np.zeros((n,4)); y=np.array([r[4] for r in row]); A=np.array([r[1] for r in row]); rt=np.array([r[2] for r in row]); st=np.array([r[5] for r in row]); q=np.array([r[0] for r in row])
for z,r in enumerate(row): X[z,:len(r[3])]=r[3]; M[z,:len(r[3])]=1
a=A[:,None]; o,p,g=X[...,0],X[...,1],X[...,2]
def nl(u,y,M): u=np.where(M>0,u,-1e9); u=u-u.max(1,keepdims=True); return -(u[np.arange(len(y)),y]-np.log(np.exp(u).sum(1)))
mods={'arguments cut own weight only':(4,lambda w,i:(w[0]+w[3]*a[i])*o[i]+w[1]*p[i]+w[2]*g[i]),'arguments shrink everything':(4,lambda w,i:(1+w[3]*a[i])*(w[0]*o[i]+w[1]*p[i]+w[2]*g[i])),'own cut differs for right holders':(6,lambda w,i:(w[0]+w[3]*a[i]+(w[4]+w[5]*a[i])*rt[i][:,None])*o[i]+w[1]*p[i]+w[2]*g[i])}
def fit(k,i,w0=None): d,f=mods[k]; return minimize(lambda w:nl(f(w,i),y[i],M[i]).mean()+.001*w@w,np.r_[2,1,.5,np.zeros(d-3)] if w0 is None else w0,method='BFGS').x
al=np.arange(n); u=np.unique(q); ro={z:np.where(q==z)[0] for z in u}; W={k:fit(k,al) for k in mods}; fo=dict(zip(u,rng.permutation(len(u))%10)); f=np.array([fo[z] for z in q]); L={k:np.zeros(n) for k in mods}
for k in mods:
    for h in range(10): L[k][f==h]=nl(mods[k][1](fit(k,np.where(f!=h)[0],W[k]),np.where(f==h)[0]),y[f==h],M[f==h])
print(n,'moves',len(u),'questions'); 
for k in mods: print(f'  {k:34s} weights {W[k].round(2).tolist()} held-out error {L[k].mean():.4f}')
B=np.array([fit('own cut differs for right holders',np.concatenate([ro[z] for z in rng.choice(u,len(u))]),W['own cut differs for right holders']) for _ in range(150)]); S=np.array([fit('arguments shrink everything',np.concatenate([ro[z] for z in rng.choice(u,len(u))]),W['arguments shrink everything']) for _ in range(150)]); D=np.array([fit('arguments cut own weight only',np.concatenate([ro[z] for z in rng.choice(u,len(u))]),W['arguments cut own weight only']) for _ in range(150)])
c=lambda b:'[%+.2f, %+.2f]'%tuple(np.percentile(b,[2.5,97.5])); print('  arguments x right holder %+.2f %s | common shrink %+.2f %s'%(W['own cut differs for right holders'][5],c(B[:,5]),W['arguments shrink everything'][3],c(S[:,3])))
e=L['arguments shrink everything']-L['arguments cut own weight only']; s=np.array([e[ro[z]].sum() for z in u]); k_=np.array([len(ro[z]) for z in u]); I=rng.integers(0,len(u),(5000,len(u))); print('  shrink error minus own-only error %+.4f %s (above 0 = own-only is better)'%(e.mean(),'[%+.4f, %+.4f]'%tuple(np.percentile(s[I].sum(1)/k_[I].sum(1),[2.5,97.5]))))
for r in(0,1): print(f'  holders of a {"right" if r else "wrong"} answer keep it: votes only {st[(A==0)&(rt==r)].mean():.3f}, with arguments {st[(A==1)&(rt==r)].mean():.3f} (n={((A==1)&(rt==r)).sum()})')
