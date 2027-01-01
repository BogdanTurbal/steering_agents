"""Note 39. No API calls."""
import json,collections,numpy as np; rng=np.random.default_rng(0)
ci=lambda v:(lambda v:'%+.3f [%+.3f, %+.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float))
def tie(h,g): c=collections.Counter(h); m=max(c.values()); return (c[g]==m)/sum(x==m for x in c.values())
AJ=json.load(open('../laws18_20261231/all.json')); g=AJ['gold']; W={w['q']:w['H'] for w in AJ['deb'] if w['plain'] and w['model']=='Qwen4'}; A=['ref-high','solo-high','ref-low','solo-low']
Z=[json.loads(l) for l in open('paid_think39.jsonl')]; R={z['key']:z['label'] for z in Z if z['label']}; DS={z['key']:z['label'] for z in map(json.loads,open('paid_ref2.jsonl')) if z['label']}
for a in A:
    z=[x for x in Z if x['key'].startswith(a+'|')]; t=[x['tok'][1] or 0 for x in z]; print(f"{a:10s} calls {len(z)} answered {sum(k.startswith(a+'|') for k in R)} output tokens median {np.median(t):.0f} mean {np.mean(t):.0f} cut off {sum(x['finish']=='length' for x in z)} cost/call ${np.mean([x['cost'] for x in z]):.5f}")
print('total $%.4f'%sum(x['cost'] for x in Z)); qs=sorted({x['key'].split('|')[1] for x in Z}); B=[q for q in qs if all(f'{a}|{q}' in R for a in A)]; s=lambda a:np.array([float(R.get(f'{a}|{q}')==g[q]) for q in B]); d=np.array([tie(W[q][-1],g[q]) for q in B])
print(len(qs),'questions,',len(B),'with all four answers: vote %.3f debate %.3f '%(np.mean([tie(W[q][0],g[q]) for q in B]),d.mean()),{a:round(s(a).mean(),3) for a in A},'DeepSeek',{a:round(np.mean([DS.get(f'{a}|{q}')==g[q] for q in B]),3) for a in('ref','solo')},'somebody right %.3f'%np.mean([g[q] in W[q][0] for q in B]))
for a in('ref-high','solo-high'): print(a,'minus debate',ci(s(a)-d))
print('ref-high minus solo-high',ci(s('ref-high')-s('solo-high')),'\nhigh minus low, ref',ci(s('ref-high')-s('ref-low')),'solo',ci(s('solo-high')-s('solo-low')))
