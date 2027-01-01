"""Collect splits and all first answers, embed reasoning texts with a frozen small model. Writes data.json and emb.npz."""
import json,os,collections,time,numpy as np,torch
from transformers import AutoModel,AutoTokenizer
os.chdir(os.path.dirname(os.path.abspath(__file__))); E='../'; gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
def load(*fs):
    d={}
    for f in fs:
        for l in open(E+f): r=json.loads(l); d[r['key']]=r
    return d
SETS={'03':load('recognition_qwen4_20261230/records.jsonl','split155_20261230/debate.jsonl'),'05':load('confirm31_20261230/records.jsonl'),'11':load('validate11_20261231/records.jsonl'),'14':load('cheap14_20261231/records.jsonl')}
T=[];ix={};S=[];ALL=[]
def add(r):
    k=r['key']
    if k not in ix: t=(r.get('think') or ''); t=t if len(t)<=4000 else t[:1500]+' ... '+t[-2500:]; ix[k]=len(T); T.append(t+'\nAnswer: '+((r['parsed'] or {}).get('rationale') or ''))
    return ix[k]
lb=lambda N,k:((N.get(k) or {}).get('parsed') or {}).get('label')
for s,N in SETS.items():
    qs=sorted({k.split('|')[1] for k in N if k.startswith('r0|')})
    for q in qs:
        k0=[f'r0|{q}|a{i}' for i in range(1,5)]; l0=[lb(N,k) for k in k0]
        if None in l0: continue
        e0=[add(N[k]) for k in k0]; ALL.append(dict(q=q,l0=l0,e0=e0,g=gold[q]))
        if len(set(l0))==1: continue
        h=[]
        for t in range(2,7):
            ks=[f'{q}#t0|{t}|rev:debate|a{i}' for i in range(1,5)]
            if any(k not in N for k in ks): break
            h.append([lb(N,k) for k in ks])
            if len(set(h[-1]))==1 and h[-1][0]: break
        if not h or not(len(h)==5 or(len(set(h[-1]))==1 and h[-1][0])): continue
        m=collections.Counter(x for x in h[-1] if x).most_common(); fd=m[0][0] if len(m)==1 or m[0][1]>m[1][1] else lb(N,f'{q}#t0|6|orch:debate|orchestrator')
        S.append(dict(q=q,set=s,l0=l0,h1=h[0],e0=e0,e1=[add(N[f'{q}#t0|2|rev:debate|a{i}']) for i in range(1,5)],g=gold[q],debate=float(fd==gold[q])))
json.dump(dict(S=S,ALL=ALL),open('data.json','w')); print('splits',len(S),collections.Counter(w['set'] for w in S),'questions',len(ALL),'texts',len(T),flush=True)
n='Qwen/Qwen3-Embedding-0.6B'; tk=AutoTokenizer.from_pretrained(n,padding_side='left'); M=AutoModel.from_pretrained(n,dtype=torch.float16).to('mps').eval(); torch.mps.set_per_process_memory_fraction(.35)
o=np.argsort([len(t) for t in T]); H=M.config.hidden_size; P='emb_part.npy'; X=np.load(P) if os.path.exists(P) else np.full((len(T),H),np.nan,np.float32); t0=time.time(); a=0; nb=0
with torch.inference_mode():
    while a<len(o):
        B=max(4,min(32,20000//max(1,len(T[o[min(a+31,len(o)-1)]])))); b=o[a:a+B]; a+=B
        if np.isfinite(X[b]).all(): continue
        z=tk([T[i] for i in b],padding=True,truncation=True,max_length=1216,pad_to_multiple_of=64,return_tensors='pt').to('mps'); v=M(**z,use_cache=False).last_hidden_state[:,-1].float(); X[b]=torch.nn.functional.normalize(v,dim=1).cpu().numpy(); nb+=1
        if nb%20==0: torch.mps.empty_cache()
        if nb%100==0: np.save(P,X); print(f'{a}/{len(o)} {time.time()-t0:.0f}s gpu {torch.mps.driver_allocated_memory()/1e9:.1f}GB',flush=True)
assert np.isfinite(X).all(); np.savez_compressed('emb.npz',X=X.astype(np.float16)); os.path.exists(P) and os.remove(P); print('done',X.shape,f'{time.time()-t0:.0f}s')
