"""Sure and right? Does voting help? Same model on both question sets, plus Qwen4 on ours."""
import json,collections,numpy as np; rng=np.random.default_rng(0)
def rd(f): 
    d=collections.defaultdict(dict)
    for l in open(f):
        r=json.loads(l); k=r['key'].split('|')
        if k[0]=='r0' and r['parsed']: d[k[1]][k[2]]=r['parsed']['label']
    return d
GM={json.loads(l)['id']:json.loads(l)['gold'] for l in open('medqa.jsonl')}; A=json.load(open('../laws18_20261231/all.json')); GX=A['gold']
def ci(v): v=np.array(v,float); return '%.3f [%.3f, %.3f]'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(4000,len(v)))].mean(1),[2.5,97.5])) if len(v) else '-'
def show(n,d,G,k):
    X=[(q,list(v.values())[:k]) for q,v in d.items() if len(v)>=k]; one=[np.mean([x==G[q] for x in v]) for q,v in X]; vt=[]; sure=[]; spl=[]
    for q,v in X:
        c=collections.Counter(v); m=max(c.values()); t=(c[G[q]]==m)/sum(x==m for x in c.values()); vt.append(t); (sure if len(c)==1 else spl).append((t,np.mean([x==G[q] for x in v]),G[q] in c))
    print(f'\n{n}: {len(X)} questions, {k} answers each\n  one answer right      {ci(one)}\n  all {k} agree          {len(sure)/len(X):.2f} of questions; right then {ci([a for a,_,_ in sure])}\n  vote minus one answer {ci(np.array(vt)-np.array(one))}\n  splits: {len(spl)}; vote right {ci([a for a,_,_ in spl])}, right answer proposed {np.mean([c for *_,c in spl]) if spl else 0:.2f}')
g=rd('gemma_medqa.jsonl'); print('answers per question',collections.Counter(len(v) for v in g.values())); show('Gemma on MedQA (ordinary)',g,GM,3); show('Gemma on MedQA (ordinary)',g,GM,4); show('Gemma on our benchmark',rd('gemma_mx.jsonl'),GX,1)
q4={w['q']:{str(i):x for i,x in enumerate(w['l'])} for w in A['first']}; show('Qwen4 on our benchmark',q4,GX,3); show('Qwen4 on our benchmark',q4,GX,4)
