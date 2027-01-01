"""Debates of one model (Gemma) on ordinary questions and on our benchmark: gain over the vote, and the formula's push to the right answer against the pull."""
import sys,contextlib,io; sys.path.insert(0,'../pull23_20261231'); from pm import *
with contextlib.redirect_stdout(io.StringIO()): exec(open('wall.py').read())
def deb(f,G):
    N={}
    for l in open(f):
        r=json.loads(l)
        if r['parsed']: N[r['key']]=r['parsed']['label']
    o=[]; un=0
    for q in {k.split('|')[1] for k in N if k.startswith('r0|')}:
        H=[[N.get(f'r0|{q}|a{i}') for i in range(1,5)]]
        if None in H[0]: continue
        if len(set(H[0]))==1: un+=1; continue
        for t in range(2,7):
            h=[N.get(f'{q}|{t}|a{i}') for i in range(1,5)]
            if None in h: break
            H.append(h)
        if len(H)>1: o.append(dict(q=q,H=H))
    return o,un
tie=lambda h,g:(lambda c:(c[g]==max(c.values()))/sum(v==max(c.values()) for v in c.values()))(collections.Counter(h))
B=['k1','c1','k2','c2','tau','sQ']; sets={}
for n,f,G in(('MedQA (ordinary)','gemma_medqa.jsonl',GM),('our benchmark','gemma_mx.jsonl',GX)):
    show(n,rd(f),G,4); D,un=deb(f,G); fin=[w for w in D if len(set(w['H'][-1]))==1 or len(w['H'])==6]; v=np.array([tie(w['H'][0],G[w['q']]) for w in fin]); e=np.array([tie(w['H'][-1],G[w['q']]) for w in fin]); has=np.array([G[w['q']] in w['H'][0] for w in fin])
    print(f'  debates {len(fin)}: vote {ci(v)} -> debate {ci(e)}; gain {ci(e-v)}\n  only where the right answer was proposed ({has.sum()}): vote {ci(v[has])} -> debate {ci(e[has])}; gain {ci((e-v)[has])}; ends unanimous {np.mean([len(set(w["H"][-1]))==1 for w in fin]):.2f}; rounds {np.mean([len(w["H"])-1 for w in fin]):.1f}')
    d=Data(D,G); d.draws(1024,8); p=fit(d,B); r=np.random.default_rng(0); b=[fit(d,B,w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,it=10) for _ in range(60)]; print('  formula: '+' | '.join('%s %.2f [%.2f, %.2f]'%(k,p[k],*np.percentile([z[k] for z in b],[2.5,97.5])) for k in B)); sets[n]=[z['tau'] for z in b],p['tau']
a,b=sets.values(); d=np.array(a[0])-np.array(b[0]); print('\npush to the right answer, ordinary minus ours: %+.2f [%+.2f, %+.2f]'%(a[1]-b[1],*np.percentile(d,[2.5,97.5])))
