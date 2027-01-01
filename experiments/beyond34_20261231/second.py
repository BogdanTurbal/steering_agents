"""Note 35: the second-thoughts rule on fresh re-checks, Gemma 3-against-1 splits."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('waver.py').read())
R2=lab('paid_recheck2.jsonl'); X=[]
for s in('medqa','ours'):
    N=R0[s]
    for q,l in panels(s).items():
        if sorted(collections.Counter(l).values())!=[1,3]: continue
        P=path(lambda t,i:N.get(f'{q}|{t}|a{i}'),l); C=[[RE.get(f'{s}|{q}|a{i}') for i in range(1,5)]]+[[R2.get(f'{s}|{q}|a{i}|{n}') for i in range(1,5)] for n in(1,2)]
        if not P or any(None in c for c in C): continue
        g=G[s][q]; v=collections.Counter(l); b=min(v,key=v.get); a=max(v,key=v.get); j=l.index(b); d=tie(P[-1],g); act=[c[j]==b and any(c[i]==b for i in range(4) if i!=j) for c in C]
        X.append(dict(s=s,q=q,d=d,b=float(b==g),a=float(a==g),act=act,mv=sum(c[i]==b for c in C for i in range(4) if i!=j),keep=sum(c[j]==b for c in C)))
for s in('medqa','ours',''):
    Y=[x for x in X if x['s'].startswith(s)]; d=np.array([x['d'] for x in Y]); b=np.array([x['b'] for x in Y]); act=np.array([x['act'] for x in Y],float); print(f'{s or "both"}: {len(Y)} splits 3-1; debate {d.mean():.3f}; rule acts per pass {act.sum(0)}')
    print('  1) two fresh passes, minus debate',ci((act[:,1:]*(b-d)[:,None]).mean(1)),'| old pass',ci(act[:,0]*(b-d)))
    an=act.max(1); print('  2) any of three passes: acts',int(an.sum()),'minus debate',ci(an*(b-d)),'| minus one pass',ci(an*(b-d)-(act*(b-d)[:,None]).mean(1)))
    f=(act[:,1:].max(1)>0)&(act[:,0]==0); print('  only in fresh passes, on questions the first pass did not flag: n=%d lone %.2f debate %.2f | %s'%(f.sum(),b[f].mean(),d[f].mean(),ci((b-d)[f])) if f.any() else '')
print('3) majority re-checks (of 9) that moved to the lone answer')
for lo,hi in((0,0),(1,1),(2,3),(4,9)):
    Y=[x for x in X if lo<=x['mv']<=hi]
    if Y: print(f'  {lo}-{hi}: n={len(Y)} lone right {np.mean([x["b"] for x in Y]):.2f}, majority right {np.mean([x["a"] for x in Y]):.2f}, debate {np.mean([x["d"] for x in Y]):.2f}; lone keeps {np.mean([x["keep"]/3 for x in Y]):.2f}')
