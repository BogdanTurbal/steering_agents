"""Do supporters who just switched to an answer hold it better than long-time supporters of the SAME answer in the SAME state? Paired within state and answer, bootstrap by question."""
import json,collections,numpy as np
rng=np.random.default_rng(0); ST=[s for s in json.load(open('states.json')) if s['t']]; R={}
for f in('records.jsonl','records_C.jsonl'):
    for l in open(f): r=json.loads(l); R[r['key']]=(r['parsed'] or {}).get('label')
C=json.load(open('cases.json')); K={(s['q'],s['t']):s for s in ST if s['M']=='Qwen4'}
def ci(d):
    q=sorted({k for k,_ in d}); g=collections.defaultdict(list); [g[k].append(v) for k,v in d]; S=np.array([sum(g[k]) for k in q]); n=np.array([len(g[k]) for k in q]); J=rng.integers(0,len(q),(5000,len(q))); return '%+.3f [%+.3f, %+.3f] n=%d on %d questions'%(S.sum()/n.sum(),*np.percentile(S[J].sum(1)/n[J].sum(1),[2.5,97.5]),n.sum(),len(q))
def show(name,S,nx):
    pair=[];lv=collections.defaultdict(list); two=[]
    for s in S:
        a=nx(s); c=collections.Counter(s['now']); p=collections.Counter(s['prev'])
        for o in c:
            k={w:[a[i]==o for i in range(4) if s['now'][i]==o and (s['prev'][i]!=o)==w and a[i]] for w in(True,False)}; g=int(np.sign(c[o]-p[o]))
            for w in k: lv[(g,w)]+=[(s['q'],x) for x in k[w]]
            if k[True] and k[False]: pair.append((s['q'],np.mean(k[True])-np.mean(k[False])))
    print('\n'+name); 
    for (g,w),d in sorted(lv.items(),reverse=True): print('  answer %-6s | %-13s keep %s'%({1:'gained',0:'same',-1:'lost'}[g],'just switched' if w else 'long-time',ci(d)))
    print('  SAME answer, same state: just switched minus long-time',ci(pair) if pair else '-')
for M in('Qwen4','Qwen3.8'): show(M+' saved',[s for s in ST if s['M']==M],lambda s:s['next'])
S=[K[(c['q'],c['t'])] for c in C]
for v in 'ACB': show('39 cases, version '+v,S,lambda s:[R.get(f"{s['q']}|{s['t']}|{v}|a{i}") for i in range(1,5)])
