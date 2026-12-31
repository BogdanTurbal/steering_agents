import numpy as np, json, sympy as sp, warnings
from scipy.optimize import minimize
warnings.filterwarnings('ignore'); K=6; NM=['own','peers','firm','alone','firmpeers','check']; S=sp.symbols(NM); rng=np.random.default_rng(0)
def ld(n): d=np.load(n+'.npz'); return d['X'],d['y'].reshape(-1,K),d['m'].reshape(-1,K),d['q']
O,OL,F=ld('old'),ld('old_labels'),ld('fresh'); 
def nl(f,c,D):
    s=np.broadcast_to(np.asarray(f(c,*D[0].T),float),(len(D[0]),)).reshape(-1,K); s=np.where(D[2]>0,s,-1e9)
    if not np.isfinite(s).all(): return np.full(len(s),50.)
    s=s-s.max(1,keepdims=True); return np.log(np.exp(s).sum(1))-(s*D[1]).sum(1)
def sub(D,g): return D[0][np.repeat(g,K)],D[1][g],D[2][g],D[3][g]
def fit(f,c0,D):
    if not len(c0): return np.array([])
    o=lambda c:nl(f,c,D).mean()+1e-4*np.sum(np.square(c)); b=min((minimize(o,np.array(c0)*k,method=me) for k in(1,.7) for me in('L-BFGS-B','Nelder-Mead')),key=lambda r:r.fun); return b.x
def make(eq):
    e=sp.sympify(eq,locals=dict(zip(NM,S))); fl=sorted(e.atoms(sp.Float),key=str); C=sp.symbols(f'c0:{len(fl)}'); e2=e.xreplace(dict(zip(fl,C))); g=sp.lambdify([*C,*S],e2,'numpy'); return e2,(lambda c,*x:g(*c,*x)),[float(v) for v in fl]
uq=np.unique(O[3]); fo=dict(zip(rng.permutation(uq),np.arange(len(uq))%5)); fv=np.array([fo[z] for z in O[3]])
def by(l,q): u,i=np.unique(q,return_inverse=True); return np.bincount(i,l),np.bincount(i)
def cv(f,c0):
    l=np.zeros(len(fv)); 
    for k in range(5): l[fv==k]=nl(f,fit(f,c0,sub(O,fv!=k)),sub(O,fv==k))
    return l
def gain(a,b,q): A,n=by(a,q); B,_=by(b,q); d=A-B; bs=[(lambda i:d[i].sum()/n[i].sum())(rng.integers(0,len(d),len(d))) for _ in range(5000)]; return '%+.4f [%+.4f, %+.4f]'%(d.sum()/n.sum(),*np.percentile(bs,[2.5,97.5]))
own,peers,firm,alone,fp,ck=range(6); is_=lambda p,k:(np.round(p)==k)*1.
HAND={'V6-style (stay + 1,2,3 peers)':(lambda c,*x:c[0]*x[own]+c[1]*is_(x[peers],1)+c[2]*is_(x[peers],2)+c[3]*is_(x[peers],3),[1.4,1.6,2.8,3.5]),
 'current (adds firm, moved alone)':(lambda c,*x:c[0]*x[own]+c[1]*is_(x[peers],1)+c[2]*is_(x[peers],2)+c[3]*is_(x[peers],3)+c[4]*x[firm]+c[5]*x[alone]*(1-x[own]),[1,1.6,2.8,3.5,.6,1.3]),
 'hand-made: own, peers, firm, firmpeers':(lambda c,*x:c[0]*x[own]+c[1]*x[peers]+c[2]*x[firm]+c[3]*x[fp],[.8,.8,.8,.5])}
R=[]
for n,(f,c0) in HAND.items(): R.append((n,None,f,c0,cv(f,c0),0))
seen=set()
for z in json.load(open('formulas.json')):
    try:
        e,f,c0=make(z['eq']); k=str(e)
        if k in seen or len(c0)>8: continue
        seen.add(k); R.append((str(sp.N(sp.sympify(z['eq'],locals=dict(zip(NM,S))),3)),e,f,c0,cv(f,c0),z['complexity']))
    except Exception as x: print('skip',z['eq'][:60],repr(x)[:60])
P=[r for r in R if r[1] is not None]; best=min(P,key=lambda r:r[4].mean()); sb,_=by(best[4],O[3]); se=sb.std(ddof=1)*np.sqrt(len(sb))/len(best[4]); ok=[r for r in P if r[4].mean()<=best[4].mean()+se]; pick=min(ok,key=lambda r:(r[5],r[4].mean()))
print(len(P),'distinct formulas; best CV %.4f (complexity %d), SE %.4f -> picked complexity %d'%(best[4].mean(),best[5],se,pick[5])); print('front (best CV loss by complexity):')
for k in sorted({r[5] for r in P}): r=min((r for r in P if r[5]==k),key=lambda r:r[4].mean()); print(f'  {k:2d} {r[4].mean():.4f}  {r[0][:150]}')
cur=R[1]; print('\nFitted on old, scored:'); T=[]
for nm,r in [(r[0],r) for r in R[:3]]+[('PICKED',pick),('BEST CV (exploratory)',best)]:
    c=fit(r[2],r[3],O); lf=nl(r[2],c,F); T.append((nm,lf)); cc=fit(cur[2],cur[3],O)
    print(f'{nm:40s} old CV {r[4].mean():.4f} | FRESH {lf.mean():.4f} gain over current {gain(nl(cur[2],cc,F),lf,F[3])} | labels-only (old, not refitted) {nl(r[2],c,OL).mean():.4f}')
    if r[1] is not None: print('     formula:',r[1],'| constants',c.round(2))
    else: print('     constants',np.round(c,2))
