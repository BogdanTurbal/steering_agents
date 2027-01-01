import contextlib,io,json
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze.py').read())
for l in open('records_C.jsonl'): r=json.loads(l); R[r['key']]=(r['parsed'] or {}).get('label')
L['C']=[[R.get(f"{s['q']}|{s['t']}|C|{g}") for g in AG] for s in C]; print('missing in C',sum(x is None for a in L['C'] for x in a))
for v in 'ACB':
    k={w:[(x==s['now'][i]) for a,s in zip(L[v],C) for i,x in enumerate(a) if x and s['now'][i]==s[w]] for w in('riser','other')}
    per=[[np.mean([x==s['now'][i] for i,x in enumerate(a) if x and s['now'][i]==s[w]] or [np.nan]) for w in('riser','other')] for a,s in zip(L[v],C)]; per=np.array(per); print(f"{v}: riser share {ci(sh(v))} | keep own: riser side {np.mean(k['riser']):.3f}, other side {np.mean(k['other']):.3f}, gap {ci(per[:,0]-per[:,1])}")
print('C - B',ci(sh('C')-sh('B')),'| C - A',ci(sh('C')-sh('A'))); f=lambda a,b:np.corrcoef(sh(a),sh(b))[0,1]; print('agreement across cases: A-C %.2f, B-C %.2f, A-B %.2f, saved-A %.2f, saved-C %.2f'%(f('A','C'),f('B','C'),f('A','B'),f('saved','A'),f('saved','C')))
