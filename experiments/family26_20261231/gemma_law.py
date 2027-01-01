"""Qwen formula applied unchanged to Gemma's debates, two question sets. And: where does debate gain over the vote, by the shape of the first split?"""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('wall2.py').read())
FIT={'Qwen3.8':dict(k1=1.44,c1=1.42,k2=.88,c2=1.21,tau=.67,sQ=1.24,sF=.79),'Qwen4':dict(k1=2.12,c1=1.88,k2=1.31,c2=1.24,tau=.82,sQ=1.11,sF=.68)}; D3,G3=load('Qwen3.8'); D4,_=load('Qwen4'); NP={}
for n,D in(('Qwen3.8',D3),('Qwen4',D4)): d=Data(D,G3); d.draws(4,2); NP[n]=fit(d,['k1','c1','k2','c2','tau'])
acc=lambda D,G:np.mean([tie(w['H'][-1],G[w['q']]) for w in D]); un=lambda D:np.mean([len(set(w['H'][-1]))==1 for w in D]); DS={}
for n,f,G in(('MedQA','gemma_medqa.jsonl',GM),('our benchmark','gemma_mx.jsonl',GX)):
    D,_=deb(f,G); DS['Gemma, '+n]=(D,G); d=Data(D,G); d.draws(2048,16); L=lambda p:-loglik(d,ten(p)).detach().cpu().numpy(); _,_,own=cv(d,['k1','c1','k2','c2','tau','sQ']); print(f'\nGemma, {n}: {len(D)} debates, {int(d.na.sum())} answers. Fitted on Gemma itself, held out: error {own.sum()/d.na.sum():.3f} | real right after debate {acc(D,G):.3f}, momentum {momentum(D,G):.2f}')
    for m in FIT: a,b=L(NP[m]),L(FIT[m]); S=simulate(D,G,FIT[m],np.random.default_rng(0),reps=60); print(f'  {m} formula unchanged: votes only {a.sum()/d.na.sum():.3f}, with the pull {b.sum()/d.na.sum():.3f} | pull helps by {cmp(d,a,b)} | against fitted on Gemma {cmp(d,own,b)} | predicted right {acc(S,G):.3f}')
DS['Qwen3.8, our benchmark']=(D3,G3); DS['Qwen4, our benchmark']=(D4,G3); print('\nright: vote -> debate by first split; only questions where the right answer was proposed')
for n,(D,G) in DS.items():
    for sh in((3,1),(2,2),(2,1,1),(1,1,1,1)):
        X=[w for w in D if tuple(sorted(collections.Counter(w['H'][0]).values(),reverse=True))==sh and G[w['q']] in w['H'][0]]
        if len(X)<5: continue
        extra=''
        if sh==(3,1): mi=[w for w in X if w['H'][0].count(G[w['q']])==1]; ma=[w for w in X if w['H'][0].count(G[w['q']])==3]; extra=f' | right minority wins {acc(mi,G) if mi else float("nan"):.2f} (n={len(mi)}), right majority loses {1-acc(ma,G) if ma else float("nan"):.2f} (n={len(ma)})'
        v=np.array([tie(w['H'][0],G[w['q']]) for w in X]); e=np.array([tie(w['H'][-1],G[w['q']]) for w in X]); print(f'  {n:24s} {"-".join(map(str,sh)):8s} n={len(X):3d} {v.mean():.2f} -> {e.mean():.2f} gain {ci(e-v)}{extra}')
