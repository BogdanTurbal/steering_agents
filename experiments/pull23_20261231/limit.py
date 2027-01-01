"""How right can debate be under the fitted law? Right answer gets +tau, every answer gets a random pull. Compare: real final accuracy, model debate, following the pull perfectly (endless debate), and what a smaller pull would give."""
from pm import *
FIT={'Qwen3.8':dict(k1=1.46,c1=1.44,k2=.87,c2=1.2,tau=.63,sQ=1.25,sF=.79),'Qwen4':dict(k1=2.14,c1=1.9,k2=1.33,c2=1.26,tau=.82,sQ=1.08,sF=.74)}
def acc(D,G):
    v=[]
    for w in D:
        c=collections.Counter(x for x in w['H'][-1] if x); m=max(c.values()); t=[o for o in c if c[o]==m]; v.append((G[w['q']] in t)/len(t))
    return np.mean(v)
rng=np.random.default_rng(0)
for M in FIT:
    D,G=load(M); p=FIT[M]; has=np.mean([G[w['q']] in w['H'][0] for w in D]); f=lambda **k:acc(simulate(D,G,{**p,**k},np.random.default_rng(1),reps=12),G)
    def ideal(s,t=p['tau'],pop=0): 
        r=[]
        for w in D:
            O=sorted(set(w['H'][0])); g=np.array([o==G[w['q']] for o in O]); u=t*g+s*rng.normal(size=(300,len(O)))+pop*np.array([w['H'][0].count(o) for o in O]); r.append(g[u.argmax(1)].mean())
        return np.mean(r)
    print(f"\n{M}: {len(D)} splits, right answer among the first answers {has:.3f}\n  first vote (ties shared) {acc([dict(q=w['q'],H=w['H'][:1]) for w in D],G):.3f} | real debate {acc(D,G):.3f} | model debate {f():.3f}\n  model without round pull {f(sF=0):.3f} | without any pull {f(sF=0,sQ=0):.3f} | half question pull {f(sQ=p['sQ']/2):.3f} | double push to the right answer {f(tau=2*p['tau']):.3f}\n  follow question pull + right push exactly {ideal(p['sQ']):.3f} | average of 2 independent pulls {ideal(p['sQ']/2**.5):.3f} | of 4 {ideal(p['sQ']/2):.3f} | of 10 {ideal(p['sQ']/10**.5):.3f}",flush=True)
