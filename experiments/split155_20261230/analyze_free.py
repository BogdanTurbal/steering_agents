import re,io,contextlib
src=open('analyze.py').read().split("# choice model")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
G=load('free.jsonl'); M=collections.defaultdict(dict)
for k,r in G.items(): m,q=k.split('|'); M[m.split('/')[1].replace(':free','')][q]=(r['parsed'] or {}).get('label')
ci=lambda d:'%.3f [%.3f, %.3f]'%(np.mean(d),*np.percentile(rng.choice(d,(10000,len(d))).mean(1),[2.5,97.5]))
F=lambda q:np.mean([x==gold[q] for x in Fr[q]])
print('duel-only cost $%.3f, fresh $%.3f'%tuple(sum(r['cost'] for k,r in J.items() if k.startswith(p)) for p in('duel','fresh')))
for m,x in M.items():
    q=[k for k in split if k in x]
    if len(q)<20: print(m,len(q),'answers only'); continue
    a=np.array([x[k]==gold[k] for k in q],float); f=np.array([F(k) for k in q]); print(f'{m}: n={len(q)} acc {ci(a)} | fresh Qwen4 same questions {f.mean():.3f} | diff {ci(a-f)}')
    for nm,s in(('nobody right (k=0)',[k for k in q if gold[k] not in L0[k]]),('headroom',[k for k in q if k in Hq])):
        print(f'   {nm}: n={len(s)} model right {np.mean([x[k]==gold[k] for k in s]):.2f} vs fresh Qwen4 {np.mean([F(k) for k in s]):.2f}')
    w=[k for k in q if x[k]!=gold[k]]; print('   when wrong, gives a wrong answer Qwen4 also gave: %.2f'%np.mean([x[k] in L0[k] for k in w]))
    d=rows['debate r5 (judge on ties)']; l={k:float((x[k]==gold[k])) for k in q}
    pool={k:credit(L0[k]+[x[k]]*2,gold[k]) for k in q}; print('   alone vs debate, overall pts:',cmp(l,d),'| Qwen4 votes + model counted twice vs debate:',cmp(pool,d),'vs r0 vote',cmp(pool,base))
