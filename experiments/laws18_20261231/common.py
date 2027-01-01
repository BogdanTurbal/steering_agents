import numpy as np,os
from scipy.optimize import minimize
D=os.path.dirname(os.path.abspath(__file__))+'/'
def load(t): d=np.load(D+t+'.npz'); return {k:d[k] for k in d.files}
def nll(s,d,i=None):
    """loss of every row; s = scores (rows,K) for choices, (rows,) for yes/no"""
    y=d['y'] if i is None else d['y'][i]
    if s.ndim==1: return np.logaddexp(0,s)-y*s
    m=d['m'] if i is None else d['m'][i]; s=np.where(m>0,np.nan_to_num(s,nan=-1e6,posinf=1e6,neginf=-1e6),-1e9); mx=s.max(1,keepdims=True); return np.log(np.exp(s-mx).sum(1))+mx[:,0]-np.where(y>0,s,0).sum(1)
def fit(score,p0,d,i,l2=1e-4,tries=3,seed=0):
    X=d['X'][i].astype(float); r=np.random.default_rng(seed); best=None
    def f(p):
        v=nll(score(p,X),d,i).mean()+l2*float(np.sum(np.square(p))); return v if np.isfinite(v) else 1e6
    for k in range(tries):
        z=minimize(f,np.array(p0,float)*(1 if k==0 else r.uniform(.5,1.5,len(p0)))+(0 if k==0 else r.normal(0,.2,len(p0))),method='L-BFGS-B' if len(p0)>4 else 'Nelder-Mead',options=dict(maxiter=4000))
        if best is None or z.fun<best.fun: best=z
    return best.x
def boot(e,q,n=4000,seed=0):
    u,ix=np.unique(q,return_inverse=True); s=np.bincount(ix,e); c=np.bincount(ix); I=np.random.default_rng(seed).integers(0,len(u),(n,len(u))); z=s[I].sum(1)/c[I].sum(1); return '%+.4f [%+.4f, %+.4f]'%(e.mean(),*np.percentile(z,[2.5,97.5]))
L=lambda x:np.log(np.maximum(x,1e-3))
# theory baselines: name -> (score(p,X), start)
def table_move(p,X): own,pe,rd=X[...,0],X[...,1],X[...,3]>0; a=np.stack([own,pe==1,pe==2,pe==3],-1); return np.where(rd,a@p[4:],a@p[:4])
BASE={
'supply':{'urn (Dirichlet)':(lambda p,X:np.where(X[...,3]>0,p[0],L(X[...,0])),[0.]),'urn with discount (Pitman-Yor)':(lambda p,X:np.where(X[...,3]>0,L(np.exp(p[0])+X[...,2]/(1+np.exp(-p[1]))),L(X[...,0]-1/(1+np.exp(-p[1])))),[0.,0.]),'softmax of counts':(lambda p,X:p[0]*X[...,0]+p[1]*X[...,3],[1.,0.])},
'trust':{'urn (Dirichlet)':(lambda p,X:np.where(X[...,3]>0,p[0],L(X[...,0])),[0.]),'softmax of counts':(lambda p,X:p[0]*X[...,0]+p[1]*X[...,3],[1.,0.]),'softmax of shares':(lambda p,X:p[0]*X[...,0]/np.maximum(X[...,1],1)+p[1]*X[...,3],[1.,0.])},
'move':{'urn (martingale)':(lambda p,X:L(X[...,1]+np.exp(p[0])*X[...,0]+np.exp(p[1])),[0.,-2.]),'own + peers':(lambda p,X:p[0]*X[...,0]+p[1]*X[...,1],[1.,1.]),'8-number table':(table_move,[1.,1.,2.,3.]*2)},
'readout':{'first votes':(lambda p,X:p[0]*X[...,0],[1.]),'votes after round':(lambda p,X:p[0]*X[...,1],[1.]),'votes + surprise':(lambda p,X:p[0]*X[...,0]+p[1]*X[...,3],[.1,.3])},
'firm':{'constant':(lambda p,X:p[0]+0*X[...,0],[1.]),'agree':(lambda p,X:p[0]+p[1]*X[...,0],[1.,0.]),'agree + length':(lambda p,X:p[0]+p[1]*X[...,0]+p[2]*(X[...,1]-9),[1.,0.,0.])},
'right':{'constant':(lambda p,X:p[0]+0*X[...,0],[0.]),'agree':(lambda p,X:p[0]+p[1]*X[...,0],[0.,1.]),'agree + length':(lambda p,X:p[0]+p[1]*X[...,0]+p[2]*(X[...,2]-9),[0.,1.,0.])}}
