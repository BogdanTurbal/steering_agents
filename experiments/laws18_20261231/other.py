"""Does another model feel a different pull? 155 splits. Compare Nemotron's answer with a fresh Qwen4 answer as an extra vote, and measure shared mistakes."""
import json,collections,numpy as np; exec(open('causal_io.py').read()); A=json.load(open('all.json')); W={w['q']:w for w in A['deb'] if w['model']=='Qwen4'}; fr=collections.defaultdict(list); nem=collections.defaultdict(dict)
for l in open(E+b+'judge.jsonl'):
    x=json.loads(l); k=x['key'].split('|')
    if k[0]=='fresh': fr[k[1]].append((x.get('parsed') or {}).get('label'))
for l in open(E+b+'free.jsonl'):
    x=json.loads(l); k=x['key'].split('|'); nem[[z for z in k if 'nemotron' in z.lower()][0] if any('nemotron' in z.lower() for z in k) else k[-1]][[z for z in k if z.startswith('Text')][0]]=(x.get('parsed') or {}).get('label')
qs=[q for q in fr if q in W and len(fr[q])==4]; cr=lambda c,g:(lambda m:(c.get(g,0)>=m-1e-9)/sum(v>=m-1e-9 for v in c.values()))(max(c.values())); ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(np.array(e)[np.random.default_rng(0).integers(0,len(e),(8000,len(e)))].mean(1),[2.5,97.5])); print(len(qs),'splits',{k:len(v) for k,v in nem.items()})
def acc(extra,w,rd): 
    o=[]
    for q in qs: c=collections.Counter({k:float(v) for k,v in collections.Counter(x for x in W[q]['H'][rd] if x).items()}); [c.update({x:w/len(extra(q))}) for x in extra(q) if x]; o.append(cr(c,gold[q]))
    return np.array(o)
for nm,rd in(('first votes',0),('after round 1',1)):
    b0=acc(lambda q:[None],1,rd); print(f'{nm}: alone {b0.mean():.3f}')
    for w in(.9,1.5,2.5):
        a=acc(lambda q:fr[q],w,rd); print(f'   + Qwen4 worth {w}: {a.mean():.3f}',end='')
        for k,v in nem.items():
            if len(v)>100: c=acc(lambda q:[v.get(q)],w,rd); print(f' | + {k[:34]} {c.mean():.3f} (minus Qwen4 {ci(c-a)})',end='')
        print()
