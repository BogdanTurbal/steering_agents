"""Hard transfer test: fit the law on plain debates for half of the questions, predict 19 other first-round set-ups on the other half, unchanged."""
import contextlib,io,sys; from pm import *; from runs import *
_,G=load('Qwen3.8'); V=[w for n in VAN for w in run(n)]; qs=sorted({w['q'] for w in V}|{w['q'] for n in PROMPTS for w in run(n)}); half=dict(zip(qs,np.random.default_rng(0).permutation(len(qs))%2)); B=['k1','c1','k2','c2','tau']; F={}
for h in(0,1):
    d=Data([w for w in V if half[w['q']]==h],G); d.draws(1024,16)
    for n,x in(('none',[]),('q',['sQ']),('full',['sQ','sF'])): F[(h,n)]=fit(d,B+x)
def fin(D):
    v=[]
    for w in D: c=collections.Counter(x for x in w['H'][-1] if x); m=max(c.values()); t=[o for o in c if c[o]==m]; v.append((G[w['q']] in t)/len(t))
    return np.mean(v)
un=lambda D:np.mean([len(set(w['H'][-1]))==1 for w in D]); v1=lambda D:fin([dict(q=w['q'],H=w['H'][:1]) for w in D])
print(f"{'set-up':46s} splits  error none/question/full | full better than none | momentum real/pred | unanimous real/pred | right real/pred (first vote)"); T=[]
for n in VAN+PROMPTS:
    D=run(n); D=[w for w in D if len(w['H'])==6]; E={k:0 for k in('none','q','full')}; tot=0; S=[]; dif=[]
    for h in(0,1):
        X=[w for w in D if half[w['q']]!=h]; d=Data(X,G); d.draws(1024,16)
        with torch.no_grad(): e={k:-loglik(d,ten(F[(h,k)])).cpu().numpy() for k in E}
        for k in E: E[k]+=e[k].sum()
        tot+=d.na.sum(); dif+=list(zip(e['none']-e['full'],d.na)); S+=simulate(X,G,F[(h,'full')],np.random.default_rng(h),reps=8)
    a=np.array(dif); J=np.random.default_rng(0).integers(0,len(a),(2000,len(a))); z=a[J]; ci=np.percentile(z[...,0].sum(1)/z[...,1].sum(1),[2.5,97.5]); row=(momentum(D,G),momentum(S,G),un(D),un(S),fin(D),fin(S)); T.append(row)
    print(f"{n:46s} {len(D):4d}  {E['none']/tot:.3f} {E['q']/tot:.3f} {E['full']/tot:.3f} | {a[:,0].sum()/a[:,1].sum():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {row[0]:.2f} / {row[1]:.2f} | {row[2]:.2f} / {row[3]:.2f} | {row[4]:.3f} / {row[5]:.3f} ({v1(D):.3f})",flush=True)
T=np.array(T)[2:]; print('mean over other set-ups: momentum real %.2f pred %.2f | unanimous %.2f / %.2f | right %.3f / %.3f'%tuple(T.mean(0)),'| accuracy: correlation real-pred %.2f, mean abs gap %.3f'%(np.corrcoef(T[:,4],T[:,5])[0,1],np.abs(T[:,4]-T[:,5]).mean()))
