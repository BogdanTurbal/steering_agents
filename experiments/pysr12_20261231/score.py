"""Pick a formula by the pre-set rule on search data, then score once on experiment 11's questions."""
import numpy as np,json,sympy as sp,warnings,sys,io,contextlib,os
from scipy.optimize import minimize
import feat
warnings.filterwarnings('ignore'); K=6; rng=np.random.default_rng(0)
here=os.getcwd(); src=open('../validate11_20261231/analyze.py').read().split("ci=lambda")[0].replace('os.path.dirname(os.path.abspath(__file__))',repr(here+'/../validate11_20261231'))
with contextlib.redirect_stdout(io.StringIO()): exec(src)
os.chdir(here); V=[dict(q=w['q'],l0=w['l0'],s=w['s'],h1=w['h'][0],g=gold[w['q']],debate=w['debate'],vote=w['vote']) for w in W]
ci=lambda e:'%+.4f [%+.4f, %+.4f]'%(np.mean(e),*np.percentile(np.array(e,float)[rng.integers(0,len(e),(10000,len(e)))].mean(1),[2.5,97.5]))
sh=lambda D:(D[0],D[1].reshape(-1,K),D[2].reshape(-1,K),D[3])
def val(f,c,D): s=np.broadcast_to(np.asarray(f(*c,*D[0].T),float),(len(D[0]),)).reshape(-1,K); return np.where(D[2]>0,s,-1e9)
def nl(f,c,D):
    s=val(f,c,D)
    if not np.isfinite(s).all(): return np.full(len(s),50.)
    s=s-s.max(1,keepdims=True); return np.log(np.exp(s).sum(1))-(s*D[1]).sum(1)
def sub(D,g): return D[0][np.repeat(g,K)],D[1][g],D[2][g],D[3][g]
def fit(f,c0,D): return np.array([]) if not len(c0) else min((minimize(lambda c:nl(f,c,D).mean()+1e-4*np.sum(np.square(c)),np.array(c0)*k,method='Nelder-Mead',options=dict(maxiter=600)) for k in(1,.7)),key=lambda r:r.fun).x
def by(l,q): u,i=np.unique(q,return_inverse=True); return np.bincount(i,l)/np.bincount(i)
P_=lambda x,y:sp.Piecewise((y,x>0),(0,True))
for T,NM,mk in(('A',feat.NA,feat.A),('B',feat.NB,feat.B)):
    d=np.load(T+'.npz'); O=sh((d['X'],d['y'],d['m'],d['q'])); F=sh(mk(V)); S=sp.symbols(NM); loc=dict(zip(NM,S),cond=P_); uq=np.unique(O[3]); fo=dict(zip(rng.permutation(uq),np.arange(len(uq))%5)); fv=np.array([fo[z] for z in O[3]]); R=[]; seen=set()
    hand=['1.39*(firm+firmpeers)'] if T=='A' else ['1.0*votes','1.0*votes+0.5*firm','1.0*revotes','1.0*firm']
    for z in [dict(eq=h,complexity=0) for h in hand]+json.load(open(f'formulas_{T}.json')):
        try:
            e=sp.sympify(z['eq'],locals=loc); fl=sorted(e.atoms(sp.Float),key=str); C=sp.symbols(f'c0:{len(fl)}'); e2=e.xreplace(dict(zip(fl,C)))
            if (str(e2) in seen and z['complexity']) or len(fl)>8: continue
            seen.add(str(e2)); f=sp.lambdify([*C,*S],e2,'numpy'); c0=[float(v) for v in fl]; l=np.zeros(len(fv))
            for k in range(5): l[fv==k]=nl(f,fit(f,c0,sub(O,fv!=k)),sub(O,fv==k))
            R.append((str(sp.N(e,3)),z['complexity'],f,c0,l,by(l,O[3])))
        except Exception as x: print('skip',z['eq'][:70],repr(x)[:70])
    P=[r for r in R if r[1]]; best=min(P,key=lambda r:r[5].mean()); ok=[r for r in P if (r[5]-best[5]).mean()<=(r[5]-best[5]).std(ddof=1)/np.sqrt(len(uq))+1e-12]; pick=min(ok,key=lambda r:(r[1],r[5].mean()))
    print(f'\n==== {T}: {len(P)} formulas, search questions {len(uq)}, test questions {len(set(F[3]))}'); 
    for k in sorted({r[1] for r in P}): r=min((r for r in P if r[1]==k),key=lambda r:r[5].mean()); print(f'  {k:2d} {r[5].mean():.4f} {r[0][:130]}')
    ref=by(nl(R[0][2],[1.39] if T=='A' else fit(R[0][2],R[0][3],O),F),F[3])
    for nm,r in [('hand: '+x[0],x) for x in R if not x[1]]+[('PICKED '+pick[0],pick),('BEST CV (exploratory) '+best[0],best)]:
        c=[1.39] if (T=='A' and not r[1]) else fit(r[2],r[3],O); lt=by(nl(r[2],c,F),F[3]); print(f'{nm[:150]} (size {r[1]})\n     constants {np.round(c,2)} | CV {r[5].mean():.4f} | NEW {lt.mean():.4f} gain over first {ci(ref-lt)}')
        if T=='B':
            G=sh(feat.B(V,True)); s=val(r[2],c,G); mx=s.max(1,keepdims=True); a=((s>=mx-1e-9)*G[1]).sum(1)/(s>=mx-1e-9).sum(1); m={w['q']:w for w in V}; db=np.array([m[q]['debate'] for q in G[3]]); vt=np.array([m[q]['vote'] for q in G[3]]); print(f'     as voting rule on {len(a)} new splits: right {a.mean():.3f} | vote {vt.mean():.3f} debate {db.mean():.3f} | vs debate {ci(a-db)} vs vote {ci(a-vt)}')
