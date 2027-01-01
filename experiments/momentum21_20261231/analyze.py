import json,collections,numpy as np
C=json.load(open('cases.json')); R={}
for l in open('records.jsonl'): r=json.loads(l); R[r['key']]=(r['parsed'] or {}).get('label')
rng=np.random.default_rng(0); AG=['a1','a2','a3','a4']; I=rng.integers(0,len(C),(20000,len(C))); ci=lambda x:'%.3f [%.3f, %.3f]'%(np.nanmean(x),*np.nanpercentile(np.nanmean(np.array(x)[I],1),[2.5,97.5]))
L={v:[[R.get(f"{s['q']}|{s['t']}|{v}|{g}") for g in AG] for s in C] for v in 'AB'}; L['saved']=[s['saved'] for s in C]; print({v:sum(x is None for a in L[v] for x in a) for v in L},'missing')
sh=lambda v:np.array([np.mean([x==s['riser'] for x in a if x]) if any(a) else np.nan for a,s in zip(L[v],C)]); tw=lambda v:np.array([(lambda k:np.mean([x==s['riser'] for x in k]) if k else np.nan)([x for x in a if x in(s['riser'],s['other'])]) for a,s in zip(L[v],C)])
for v in('saved','A','B'):
    print(f'{v:6s} riser share {ci(sh(v))} | among the two answers {ci(tw(v))} | outside both {np.mean([x not in (s["riser"],s["other"]) for a,s in zip(L[v],C) for x in a if x]):.3f}')
    for nm,w in(('agents on the riser','riser'),('agents on the other','other')): z=[(x==s['now'][i]) for a,s in zip(L[v],C) for i,x in enumerate(a) if x and s['now'][i]==s[w]]; print(f'        {nm} keep their answer {np.mean(z):.3f} (n={len(z)})')
print('A minus B',ci(sh('A')-sh('B')),'| among the two',ci(tw('A')-tw('B')))
G={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); G[str(x['id'])]=str(x['gold'])
print('riser is right in',np.mean([G[s['q']]==s['riser'] for s in C]).round(3),'other is right in',np.mean([G[s['q']]==s['other'] for s in C]).round(3)); a,b=sh('A'),sh('B'); print('A and B per case, correlation %.2f'%np.corrcoef(a,b)[0,1])
