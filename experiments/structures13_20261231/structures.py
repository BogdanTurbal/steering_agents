"""Exploratory: small, interpretable structures, each trained on two datasets and scored on the third (leave-one-dataset-out). First data / fresh 3-1 / new questions."""
import json,os,io,contextlib,collections,numpy as np
from scipy.optimize import minimize
HERE=os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE+'/../validate11_20261231'); src=open('analyze.py').read().split("ci=lambda")[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
with contextlib.redirect_stdout(io.StringIO()): exec(src)
old=json.load(open('../pysr12_20261231/search_items.json')); f31=set(json.load(open('../confirm31_20261230/ids.json'))); D=[dict(w,ds='fresh' if w['q'] in f31 else 'first') for w in old]+[dict(q=w['q'],l0=w['l0'],s=w['s'],h1=w['h'][0],g=gold[w['q']],debate=w['debate'],ds='new') for w in W]; D=[w for w in D if None not in w['h1']]
for w in D: w['O']=sorted(set(w['l0'])|{x for x in w['s'] if x}|set(w['h1'])); w['F']=[a==b for a,b in zip(w['l0'],w['s'])]
print(collections.Counter(w['ds'] for w in D)); ds=['first','fresh','new']
def soft(u): u=u-u.max(); e=np.exp(u); return e/e.sum()
def lodo(loss,k,x0=None):   # loss(params,w)->float ; returns per-question held-out loss and params per fold
    L={};PR={}
    for h in ds:
        tr=[w for w in D if w['ds']!=h and use(w)]; o=lambda p:np.mean([loss(p,w) for w in tr])+.005*np.sum(np.square(p)); PR[h]=minimize(o,np.full(k,.5) if x0 is None else x0,method='Powell',options=dict(maxiter=12,xtol=1e-2,ftol=1e-4)).x
        for w in D:
            if w['ds']==h and use(w): L[w['q']]=loss(PR[h],w)
    return L,PR
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(np.array(e,float)[rng.integers(0,len(e),(10000,len(e)))].mean(1),[2.5,97.5]))
# ---------- A: how an agent moves
def mv(sc):
    def loss(p,w):
        t=0
        for i in range(4): u=np.array([sc(p,w,i,o) for o in w['O']]); t-=np.log(soft(u)[w['O'].index(w['h1'][i])]+1e-9)
        return t/4
    return loss
fs=lambda w,o:sum(a==o and f for a,f in zip(w['l0'],w['F'])); wv=lambda w,o:sum(a==o and not f for a,f in zip(w['l0'],w['F'])); own=lambda w,i,o:w['l0'][i]==o
use=lambda w:True; print('\nA. how an agent moves (held-out error, lower is better)')
MA={'b*F (current)':(1,lambda p,w,i,o:p[0]*fs(w,o)),'b*(F + e*waverers)':(2,lambda p,w,i,o:p[0]*(fs(w,o)+p[1]*wv(w,o))),'b*F^g (snowball)':(2,lambda p,w,i,o:p[0]*fs(w,o)**abs(p[1])),'a*mine + b*F':(2,lambda p,w,i,o:p[0]*own(w,i,o)+p[1]*fs(w,o)),'a*mine + b*(F + e*waverers)':(3,lambda p,w,i,o:p[0]*own(w,i,o)+p[1]*(fs(w,o)+p[2]*wv(w,o))),'b*F, equal lapse floor':None}
r0=None
for n,v in MA.items():
    if v is None: continue
    L,P=lodo(mv(v[1]),v[0]); q=sorted(L); x=np.array([L[z] for z in q]); r0=x if r0 is None else r0; dd=np.array([next(w['ds'] for w in D if w['q']==z) for z in q]) if 'dd' not in globals() else dd; print(f'  {n:32s} {x.mean():.4f} gain {ci(r0-x)} | by set '+' '.join(f'{d} {x[dd==d].mean():.3f}' for d in ds),'| params',[P[d].round(2).tolist() for d in ds])
# ---------- B: which answer is right
def exp_(w,b=1.39): pr=soft(np.array([b*fs(w,o) for o in w['O']])); return {o:4*x for o,x in zip(w['O'],pr)}
for w in D:
    v,r,h=(collections.Counter(z) for z in(w['l0'],w['s'],w['h1'])); e=exp_(w); w['f']={o:dict(T=v[o],D=r[o]-v[o],R=r[o],H=h[o],S=h[o]-e[o],F=fs(w,o),M=h[o]-v[o]) for o in w['O']}
use=lambda w:w['g'] in w['O']
def rt(keys):
    def loss(p,w): return -np.log(soft(np.array([sum(a*w['f'][o][k] for a,k in zip(p,keys)) for o in w['O']]))[w['O'].index(w['g'])]+1e-9)
    return loss
def acc(keys,P):
    a={}
    for w in D: s=np.array([sum(x*w['f'][o][k] for x,k in zip(P[w['ds']],keys)) for o in w['O']]); t=s>=s.max()-1e-9; a[w['q']]=(t*np.array([o==w['g'] for o in w['O']])).sum()/t.sum()
    return a
Z=np.array([[w['f'][o][k] for k in 'TDFSM'] for w in D for o in w['O']]); print('\ncorrelations between inputs T votes, D re-check change, F firm, S surprise in round 1, M round-1 change\n',np.corrcoef(Z.T).round(2))
print('\nB. which answer is right: held-out error, accuracy on all splits'); db={w['q']:w['debate'] for w in D}; qa=sorted(db); da=np.array([db[z] for z in qa]); dq=np.array([next(w['ds'] for w in D if w['q']==z) for z in qa]); print('  debate accuracy',da.mean().round(3),{d:da[dq==d].mean().round(3) for d in ds}); r0=None
for n,ks in {'votes T':'T','re-check votes R':'R','T + D (level + change)':'TD','F':'F','round-1 votes H':'H','surprise S only':'S','T + S':'TS','T + D + S':'TDS','R + S':'RS','H + S':'HS','T + M':'TM'}.items():
    L,P=lodo(rt(ks),len(ks)); q=sorted(L); x=np.array([L[z] for z in q]); r0=x if r0 is None else r0; a=acc(ks,P); aa=np.array([a[z] for z in qa]); print(f'  {n:26s} err {x.mean():.3f} gain {ci(r0-x)} | right {aa.mean():.3f} '+' '.join(f'{d} {aa[dq==d].mean():.3f}' for d in ds),'| vs debate',ci(aa-da),'| w',[P[d].round(2).tolist() for d in ds])
