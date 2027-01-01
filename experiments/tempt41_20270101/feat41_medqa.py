"""Option features. Local embedding model, no API calls. Writes feat_medqa.json"""
import json,glob,re,collections,time,numpy as np,torch; from transformers import AutoTokenizer,AutoModel; t0=time.time()
J={j['id']:j['input'] for j in map(json.loads,open('../family26_20261231/medqa.jsonl'))}; 
for x in J.values():
    if 'options' not in x: x['options']=dict((k,v.strip()) for k,v in re.findall(r'\(([A-D])\) (.*?)(?= \([A-D]\) |$)',x['question'].split('\nAnswer Choices:')[1].strip(),re.S))
print(collections.Counter(len(x['options']) for x in J.values()))
n='Qwen/Qwen3-Embedding-0.6B'; tz=AutoTokenizer.from_pretrained(n,padding_side='left'); dv='mps' if torch.backends.mps.is_available() else 'cpu'; mo=AutoModel.from_pretrained(n,dtype=torch.float16 if dv=='mps' else torch.float32).to(dv).eval()
@torch.no_grad()
def emb(S,L,bs):
    o=np.argsort([len(s) for s in S]); E=np.zeros((len(S),1024),np.float32)
    for i in range(0,len(S),bs): ix=o[i:i+bs]; b=tz([S[j] for j in ix],padding=True,truncation=True,max_length=L,return_tensors='pt').to(dv); E[ix]=torch.nn.functional.normalize(mo(**b).last_hidden_state[:,-1].float(),dim=-1).cpu().numpy()
    return E
ids=sorted(J); ST=[J[q]['question'].split('\nAnswer Choices:')[0] for q in ids]; OP=[(q,k,v) for q in ids for k,v in J[q]['options'].items()]; EO=emb([v for _,_,v in OP],64,256); print('options',round(time.time()-t0),'s',flush=True); ES=emb([s[-900:] for s in ST],256,48); print('questions',round(time.time()-t0),'s',flush=True)
STOP=set('the a an of and or in to is are was were be with for on at by from as that this which most likely patient year old'.split()); tk=lambda s:set(w for w in re.findall(r'[a-z]{3,}',s.lower()) if w not in STOP); df=collections.Counter(); N=0
for f in glob.glob('../beyond34_20261231/books/*.jsonl'):
    for l in open(f): df.update(tk(json.loads(l)['content'])); N+=1
F={}; i=0
for a,q in enumerate(ids):
    K=list(J[q]['options']); m=len(K); E=EO[i:i+m]; S=E@E.T; np.fill_diagonal(S,np.nan); sw=tk(ST[a]); F[q]={}
    for b,k in enumerate(K):
        v=J[q]['options'][k]; w=tk(v); lf=[np.log10((df[x]+1)/N) for x in w] or [0.]
        F[q][k]=dict(question=float(E[b]@ES[a]),center=float(np.nanmean(S[b])),twin=float(np.nanmax(S[b])),shared=len(w&sw)/max(len(w),1),length=len(v),common=float(np.mean(lf)),sims={K[c]:float(S[b,c]) for c in range(m) if c!=b})
    i+=m
json.dump(F,open('feat_medqa.json','w')); print('done',round(time.time()-t0),'s')
