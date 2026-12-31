import numpy as np,math
from scipy.optimize import minimize_scalar
rng=np.random.default_rng(0)
def ld(n): d=np.load(n+'.npz'); X=d['X'].reshape(-1,6,6); return X[...,2]+X[...,4],d['y'].reshape(-1,6),d['m'].reshape(-1,6),d['q']
def per(c,D): s=np.where(D[2]>0,c*D[0],-1e9); s=s-s.max(1,keepdims=True); return np.log(np.exp(s).sum(1))-(s*D[1]).sum(1)
o,f=ld('old'),ld('fresh'); both=tuple(np.concatenate([a,b]) for a,b in zip(o,f))
for nm,D in(('old',o),('fresh 3-1',f),('both',both)):
    u,i=np.unique(D[3],return_inverse=True); fit=lambda w:minimize_scalar(lambda c:(w*per(c,D)).sum(),bounds=(.2,4),method='bounded').x
    B=[fit(np.bincount(rng.integers(0,len(u),len(u)),minlength=len(u))[i]) for _ in range(300)]; print(nm,'best constant %.3f [%.2f, %.2f]'%(fit(np.ones(len(i))),*np.percentile(B,[2.5,97.5])),'| error at '+' '.join(f'{n}={v:.3f}: {per(v,D).mean():.4f}' for n,v in(('e/2',math.e/2),('ln4',math.log(4)),('sqrt2',2**.5),('1.5',1.5),('2',2))))
