import io,contextlib
src=open('combos.py').read().split("R={'votes'")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
Db=load('debate.jsonl'); d=rows['debate r5 (judge on ties)']
s=[q for q in split if sorted(collections.Counter(L0[q]).values())==[1,3]]
for nm,S_ in(('all splits',split),('3-1 splits',s)):
    full=sum(r['cost'] for k,r in Db.items() if k.split('#')[0] in S_); early=0; same=0; rr=[]
    for q in S_:
        t=next((t for t in range(1,6) if len(set(hist['debate'][q][t]))==1),5); rr.append(t); early+=sum(r['cost'] for k,r in Db.items() if k.split('#')[0]==q and int(k.split('|')[1])<=t+1)
        same+=(credit(hist['debate'][q][t],gold[q])==d[q])
    print(nm,'debate cost $%.3f, stop when unanimous $%.3f (%.0f%% saved), same right/wrong outcome %d/%d, mean rounds %.1f'%(full,early,100*(1-early/full),same,len(S_),np.mean(rr)))
allr=list(Db.values())+list(J.values()); c=np.sort([r['cost'] for r in allr])[::-1]; o=np.array([r['out'] for r in allr]); print('top 5%% of calls = %.0f%% of cost; calls over 8k tokens: %.1f%% = %.0f%% of cost; input share of cost %.0f%%'%(100*c[:len(c)//20].sum()/c.sum(),100*np.mean(o>8000),100*sum(r['cost'] for r in allr if r['out']>8000)/c.sum(),100*sum(r['inp']*.03e-6 for r in allr)/c.sum()))
# adaptive checks: stop at 8 once the >=5 rule is settled, random order
R_=random=__import__('random').Random(0); n=[]
for q in s:
    a=collections.Counter(L0[q]).most_common()[0][0]; v=[x!=a for x,_ in D[q]]
    for _ in range(50):
        R_.shuffle(v); y=k=0
        for z in v:
            k+=1; y+=z
            if y>=5 or k-y>=4: break
        n.append(k)
print('checks needed when stopping once the rule is settled: %.1f of 8'%np.mean(n))
