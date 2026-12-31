"""Gold-free decision rules built from signals we already have. EXPLORATORY: picks a candidate for a fresh-question test."""
import io,contextlib
src=open('model_v3_final.py').read().split("for a in('debate','labels'):")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
A_='ABCDEFGHIJ'
def tally(q):
    r1=hist['debate'][q][1]; l1=hist['labels'][q][1]; d=[x for x,_ in D[q]]
    return {'votes':collections.Counter(L0[q]),'firm':collections.Counter(x for x,s in zip(L0[q],solo[q][1]) if x==s),'solo1':collections.Counter(solo[q][1]),'debate1':collections.Counter(r1),'labels1':collections.Counter(l1),
      'check8':collections.Counter({k:v/2 for k,v in collections.Counter(d).items()}),'debate5':collections.Counter(hist['debate'][q][5]),'labels5':collections.Counter(hist['labels'][q][5]),'fresh':collections.Counter(Fr[q])}
TT={q:tally(q) for q in q4}
def rule(w):
    o={}
    for q in q4:
        c=collections.Counter()
        for k,x in w.items():
            for l,n in TT[q][k].items():
                if l: c[l]+=x*n
        m=max(c.values()); t=[l for l,n in c.items() if n>m-1e-9]; o[q]=(gold[q] in t)/len(t)
    return o
R={'votes':dict(votes=1),'check8':dict(check8=1),'labels1':dict(labels1=1),'debate1':dict(debate1=1),'solo1':dict(solo1=1),'votes+check':dict(votes=1,check8=1),'solo1+check':dict(solo1=1,check8=1),'labels1+check':dict(labels1=1,check8=1),'debate1+check':dict(debate1=1,check8=1),'labels5+check':dict(labels5=1,check8=1),'debate5+check':dict(debate5=1,check8=1),
 'solo1+labels1+check':dict(solo1=1,labels1=1,check8=1),'votes+solo1+labels1+check':dict(votes=1,solo1=1,labels1=1,check8=1),'debate5+labels5+check':dict(debate5=1,labels5=1,check8=1),'everything':{k:1 for k in('votes','solo1','debate1','labels1','check8','fresh','debate5','labels5')}}
dbt=rows['debate r5 (judge on ties)']
for k,w in R.items(): x=rule(w); print('%-28s %.2f%%  vs vote %s  vs debate %s'%(k,100*(U.sum()+sum(x.values())*155/len(x))/400,cmp(x,base),cmp(x,dbt)))
# only use the check where the panel is weakly split or strongly split?
for pat in sorted({tuple(sorted(collections.Counter(L0[q]).values(),reverse=True)) for q in q4},reverse=True):
    s=[q for q in q4 if tuple(sorted(collections.Counter(L0[q]).values(),reverse=True))==pat]; f=lambda x:np.mean([x[q] for q in s]); print(pat,len(s),'gold proposed %.2f'%np.mean([gold[q] in L0[q] for q in s]),{k:round(f(rule(R[k])),2) for k in('votes','check8','labels1','solo1','labels1+check')},'debate %.2f'%f(dbt))
# ceiling of a perfect chooser among proposed answers
print('perfect choice among proposed: %.1f%%'%(100*(U.sum()+sum(gold[q] in L0[q] for q in split))/400))
