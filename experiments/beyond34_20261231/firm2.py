"""A, follow-up chosen after seeing the table: 3 against 1, the lone agent firm, at least one of the three wavers. Take the lone answer? Checked separately on each batch of questions."""
import json,collections,contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('firm.py').read())
B={}
for n,f in(('batch 1','split155_20261230/solo.jsonl'),('batch 2','confirm31_20261230/records.jsonl'),('batch 3','validate11_20261231/records.jsonl')):
    for l in open('../'+f):
        k=json.loads(l)['key']
        if 'rev:solo' in k: B[k.split('#')[0]]=n
T=collections.defaultdict(list)
for w in W:
    l,s,g=w['l0'],w['s'],w['g']; v=collections.Counter(l); H=D.get((w['q'],tuple(l)))
    if sorted(v.values())!=[1,3] or not H or None in H[-1] or not(len(H)==6 or len(set(H[-1]))==1): continue
    f=collections.Counter(a for a,b in zip(l,s) if a==b); a=max(v,key=v.get); b=min(v,key=v.get)
    if f[b] and f[a]<3:
        for n in('all',B.get(w['q'],'?')): T[n].append((b==g,a==g,cr(collections.Counter(H[-1]),g),collections.Counter(H[-1])[b]>=3))
for n,t in sorted(T.items()): t=np.array(t,float); print(n,'n=%d lone right %.2f, majority right %.2f, debate right %.2f, debate ends on the lone answer %.2f | lone minus debate %s'%(len(t),*t.mean(0),ci(t[:,0]-t[:,2])))
