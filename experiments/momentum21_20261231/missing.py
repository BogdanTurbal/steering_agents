import json,collections,numpy as np
exec(open('analyze.py').read().split("for v in('saved'")[0]); D=[json.loads(l) for l in open('records.jsonl')]
c=np.array([r['cost'] for r in D]); o=np.array([r['out'] or 0 for r in D]); print('recorded cost %.4f'%c.sum(),'| median call %.5f'%np.median(c),'| ten dearest',np.sort(c)[::-1][:10].round(4).tolist(),'| tokens out of those',o[np.argsort(c)[::-1][:10]].tolist(),'| retries',collections.Counter(r['attempts'] for r in D),'finish',collections.Counter(r['finish'] for r in D))
print('cost by version',{v:round(sum(r['cost'] for r in D if r['key'].split('|')[2]==v),4) for v in 'AB'})
n={v:np.array([sum(x is not None for x in a) for a in L[v]]) for v in 'AB'}; print('answers per case A',collections.Counter(n['A'].tolist()),'B',collections.Counter(n['B'].tolist()))
def ci2(x): x=np.array(x); J=rng.integers(0,len(x),(20000,len(x))); return '%.3f [%.3f, %.3f] n=%d'%(x.mean(),*np.percentile(x[J].mean(1),[2.5,97.5]),len(x))
a,b,s=sh('A'),sh('B'),sh('saved')
for nm,m in(('all 4 answers in both versions',(n['A']==4)&(n['B']==4)),('at least 3 in both',(n['A']>=3)&(n['B']>=3)),('any answer in both',(n['A']>0)&(n['B']>0))): print(f'{nm}: saved {ci2(s[m])} | A {ci2(a[m])} | B {ci2(b[m])} | A-B {ci2((a-b)[m])}')
P=[(C[i],j) for i in range(len(C)) for j in range(4) if L['A'][i][j] and L['B'][i][j]]; pr=collections.defaultdict(list)
for i in range(len(C)):
    for j in range(4):
        if L['A'][i][j] and L['B'][i][j]: pr[i].append((L['A'][i][j]==C[i]['riser'])*1.-(L['B'][i][j]==C[i]['riser']))
print('same agent in both versions, A-B',ci2([np.mean(v) for v in pr.values()]),'agents',sum(map(len,pr.values())))
miss=n['B']<3; print('saved riser share in cases with B mostly present %.3f, with B missing 2+ %.3f'%(s[~miss].mean(),s[miss].mean()))
w=np.array([[L['A'][i][j]==C[i]['riser'] if L['A'][i][j] else np.nan for j in range(4)] for i in range(len(C))]); 
lo,hi=[np.mean([np.mean([(x==q['riser']) if x else f for x in r]) for r,q in zip(L['B'],C)]) for f in(0,1)]; print('B if every missing answer were not the riser / the riser: %.3f / %.3f'%(lo,hi))
