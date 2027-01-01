"""Same transfer test with the model's own popularity (32 extra independent samples) added. Fit on plain debates, half of the questions; predict other set-ups on the other half."""
import sys; from pm import *; from runs import *
_,G=load('Qwen3.8'); sc=collections.defaultdict(collections.Counter)
for l in open(glob.glob(B+'sc20_vote_confirm200x2_2*')[0]+'/panel/decisions.jsonl'): r=json.loads(l); sc[r['id']].update(x for a,x in r['labels'].items() if x and a not in('a1','a2','a3','a4'))
pop=lambda q,o:float(np.log((sc[q][o]+.5)/(sum(sc[q].values())+5)))
V=[w for n in VAN for w in run(n)]; qs=sorted({w['q'] for w in V}|{w['q'] for n in PROMPTS for w in run(n)}); half=dict(zip(qs,np.random.default_rng(0).permutation(len(qs))%2)); P=['k1','c1','k2','c2','tau','sQ','sF']; F={}
for h in(0,1):
    d=Data([w for w in V if half[w['q']]==h],G); d.cov([pop]); d.draws(1024,16); F[(h,0)]=fit(d,P); F[(h,1)]=fit(d,P+['x0']); print({k:round(v,2) for k,v in F[(h,1)].items()})
def simp(D,p,rng,reps):
    out=[]; g=p.get('x0',0.)
    for _ in range(reps):
        zq={}
        for w in D:
            O=sorted(set(w['H'][0])); n=len(O); z=zq.setdefault(w['q'],{}); s=np.array([p['sQ']*z.setdefault(o,rng.normal())+p['tau']*(o==G[w['q']])+g*pop(w['q'],o) for o in O]); H=[[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a=np.array(H[-1])
                if len(set(H[-1]))==1: H.append(H[-1]); continue
                on=np.eye(n)[a]; c=on.sum(0); k,cc=(p['k1'],p['c1']) if t==0 else (p['k2'],p['c2']); u=np.where(c>0,k*on+cc*(c-on)+s+p['sF']*rng.normal(size=n),-1e9); H.append((u+rng.gumbel(size=u.shape)).argmax(1).tolist())
            out.append({**w,'H':[[O[i] for i in x] for x in H]})
    return out
def fin(D):
    v=[]
    for w in D: c=collections.Counter(x for x in w['H'][-1] if x); m=max(c.values()); t=[o for o in c if c[o]==m]; v.append((G[w['q']] in t)/len(t))
    return np.mean(v)
T=[]; print(f"{'set-up':46s} error without / with popularity | gain | right: real, predicted without, with | momentum real, without, with")
for n in VAN+PROMPTS:
    D=[w for w in run(n) if len(w['H'])==6]; E=[0,0]; tot=0; dif=[]; S=[[],[]]
    for h in(0,1):
        X=[w for w in D if half[w['q']]!=h]; d=Data(X,G); d.cov([pop]); d.draws(1024,16); e=[]
        for m in(0,1):
            with torch.no_grad(): e.append(-loglik(d,ten(F[(h,m)])).cpu().numpy())
            E[m]+=e[m].sum(); S[m]+=simp(X,F[(h,m)],np.random.default_rng(h),8)
        tot+=d.na.sum(); dif+=list(zip(e[0]-e[1],d.na))
    a=np.array(dif); J=np.random.default_rng(0).integers(0,len(a),(2000,len(a))); z=a[J]; ci=np.percentile(z[...,0].sum(1)/z[...,1].sum(1),[2.5,97.5]); T.append((fin(D),fin(S[0]),fin(S[1]),momentum(D,G),momentum(S[0],G),momentum(S[1],G))); print(f"{n:46s} {E[0]/tot:.3f} / {E[1]/tot:.3f} | {a[:,0].sum()/tot:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {T[-1][0]:.3f} {T[-1][1]:.3f} {T[-1][2]:.3f} | {T[-1][3]:.2f} {T[-1][4]:.2f} {T[-1][5]:.2f}",flush=True)
T=np.array(T)[2:]; print('mean',T.mean(0).round(3).tolist(),'accuracy gap without %.3f with %.3f'%(np.abs(T[:,0]-T[:,1]).mean(),np.abs(T[:,0]-T[:,2]).mean()),'| correlation with real accuracy without %.2f with %.2f'%(np.corrcoef(T[:,0],T[:,1])[0,1],np.corrcoef(T[:,0],T[:,2])[0,1]))
