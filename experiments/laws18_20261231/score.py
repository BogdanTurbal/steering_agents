"""Choose the simplest formula within one standard error of the best on part 1, refit its constants on parts 0+1, test on part 2 against the best theory baseline."""
import sys,json,warnings,numpy as np,sympy as sp; from common import *
warnings.filterwarnings('ignore'); np.seterr(all='ignore')
def comp(eq,nm):
    sy=sp.symbols(nm); e=sp.sympify(eq,locals={n:s for n,s in zip(nm,sy)}); fl=sorted({a for a in e.atoms(sp.Float)},key=str); ps=sp.symbols(f'c0:{len(fl)}'); f=sp.lambdify(list(sy)+list(ps),e.subs(dict(zip(fl,ps))) if fl else e,'numpy')
    return (lambda p,X:np.broadcast_to(np.asarray(f(*[X[...,i] for i in range(X.shape[-1])],*p),float),X.shape[:-1])),[float(a) for a in fl]
for t in sys.argv[1:] or BASE:
    try: L=json.load(open(f'formulas_{t}.json'))
    except FileNotFoundError: continue
    d=load(t); nm=['turn' if z=='round' else str(z) for z in d['names']]; ch=np.where(d['part']==1)[0]; tr=np.where(d['part']<2)[0]; te=np.where(d['part']==2)[0]; q=d['q']; X=d['X'].astype(float); R=[]
    for r in L:
        try: f,p=comp(r['eq'],nm); e=nll(np.nan_to_num(f(p,X[ch]),nan=-50,posinf=50,neginf=-50),d,ch)
        except Exception as z: continue
        R.append((r['complexity'],e.mean(),e,r['eq'],f,p))
    R.sort(key=lambda z:z[1]); b=R[0]; u,ix=np.unique(q[ch],return_inverse=True); se=lambda e:np.std(np.bincount(ix,e))*np.sqrt(len(u))/len(e); ok=[z for z in R if z[1]-b[1]<=max(1e-9,se(z[2]-b[2]))]; ok.sort(key=lambda z:(z[0],z[1])); pk=ok[0]
    B={n:nll(f(fit(f,p0,d,tr),X[te]),d,te) for n,(f,p0) in BASE[t].items()}; bn=min(B,key=lambda n:B[n].mean()); print(f'\n{t}: best theory "{bn}" error {B[bn].mean():.4f}')
    for lab,z in(('simplest good',pk),('lowest error',b)):
        p=fit(z[4],z[5],d,tr[::max(1,len(tr)//4000)],l2=1e-6,tries=1) if z[5] else z[5]; e=nll(np.nan_to_num(z[4](p,X[te]),nan=-50,posinf=50,neginf=-50),d,te); print(f'  {lab} (size {z[0]}): {z[3][:230]}\n     constants {np.round(p,2).tolist()} | error {e.mean():.4f} | better than theory by {boot(B[bn]-e,q[te])}',flush=True)
