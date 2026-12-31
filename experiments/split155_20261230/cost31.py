import io,contextlib
src=open('combos.py').read().split("R={'votes'")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
s=[q for q in split if sorted(collections.Counter(L0[q]).values())==[1,3]]; Db=load('debate.jsonl'); So=load('solo.jsonl')
print('n',len(s),'r0 per question $%.5f'%(sum(r['cost'] for k,r in R0.items() if k.startswith('r0'))/400))
print('per 3-1: debate $%.5f duel $%.5f solo r1 $%.5f'%tuple(x/len(s) for x in(sum(r['cost'] for k,r in Db.items() if k.split('#')[0] in s),sum(r['cost'] for k,r in J.items() if k.startswith('duel') and k.split('|')[1] in s),sum(r['cost'] for k,r in So.items() if k.split('#')[0] in s and '|2|' in k))))
d=rows['debate r5 (judge on ties)']; x={}
for q in s:
    c=collections.Counter(L0[q]).most_common(); a,b=c[0][0],c[1][0]; n=sum(z==b for z,_ in D[q]); x[q]=float((b if n>=5 else a)==gold[q])
e=np.array([x[q]-d[q] for q in s]); v=np.array([base[q] for q in s]); print('exact rule on 3-1: check %.3f debate %.3f vote %.3f diff %.3f [%.3f, %.3f]'%(np.mean(list(x.values())),np.mean([d[q] for q in s]),v.mean(),e.mean(),*np.percentile(rng.choice(e,(10000,len(e))).mean(1),[2.5,97.5])),'better',(e>0).sum(),'worse',(e<0).sum())
