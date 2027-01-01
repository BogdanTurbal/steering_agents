"""C, second try: search by meaning. Keyword search proposes about 60 passages per question, a local embedding model (Qwen3-Embedding-0.6B) scores them against question + option. Agreed panels only."""
import sys; W_=sys.argv; sys.argv=['x','none']; src=open('look.py').read().split("F='../family26")[0]; exec(src); import torch
from transformers import AutoTokenizer,AutoModel
n='Qwen/Qwen3-Embedding-0.6B'; tz=AutoTokenizer.from_pretrained(n,padding_side='left'); mo=AutoModel.from_pretrained(n,dtype=torch.float16).to('mps').eval()
@torch.no_grad()
def emb(S,L=224,bs=64):
    o=np.argsort([len(s) for s in S]); E=[None]*len(S)
    for i in range(0,len(S),bs):
        ix=o[i:i+bs]; b=tz([S[j] for j in ix],padding=True,truncation=True,max_length=L,return_tensors='pt').to('mps'); h=mo(**b).last_hidden_state[:,-1].float(); h=torch.nn.functional.normalize(h,dim=-1).cpu().numpy()
        for j,v in zip(ix,h): E[j]=v
    return np.array(E)
F='../family26_20261231/'; g1=rd([F+'gemma_medqa.jsonl',F+'gemma_medqa2.jsonl']); J1=rows(F+'medqa.jsonl',g1); A=json.load(open('../laws18_20261231/all.json')); G=A['gold']; X={w['q']:w['l'] for w in A['first']}; un=[q for q in X if len(set(X[q]))==1]; r2=np.random.default_rng(1)
def pick(L,g,a,b): U=[q for q in L if len(set(L[q]))==1]; bad=sorted(q for q in U if L[q][0]!=g(q)); ok=sorted(q for q in U if L[q][0]==g(q)); return [*r2.permutation(bad)[:a]],[*r2.permutation(ok)[:b]]
b2,o2=pick(X,lambda q:G[q],110,40); J2=rows('../../data/demian/healthcare/data.jsonl',b2+o2); b1,o1=pick(g1,lambda q:str(J1[q]['gold']),60,40)
w=lambda a,b:float(a>b)+.5*(a==b); I='Instruct: Find a medical textbook passage that supports this answer to the question\nQuery: '
for name,J,L,bad,ok in(('Ours',J2,X,b2,o2),('MedQA',J1,g1,b1,o1)):
    t=time.time(); C={};Q=[];K=[]
    for q in bad+ok:
        stem,O=options(J[q]['input']); a,am=sc(stem); s=set(np.argpartition(-a,20)[:20])
        for k,o in O.items(): b,bm=sc(o); s|=set(np.argpartition(-(a/a.max()+b/bm),5)[:5]); K.append((q,k)); Q.append(I+stem[-700:]+'\nAnswer: '+o)
        C[q]=sorted(s)
    al=sorted({i for s in C.values() for i in s}); pos={i:j for j,i in enumerate(al)}; EP=emb([T[i] for i in al]); EQ=emb(Q,L=300); S=collections.defaultdict(dict)
    for (q,k),e in zip(K,EQ): z=np.sort(EP[[pos[i] for i in C[q]]]@e)[::-1]; S[q][k]=(z[0],z[:3].mean())
    print(f'\n{name}: {len(al)} passages, {time.time()-t:.0f}s')
    for m,nm in enumerate(('best passage','mean of best 3')):
        gg=lambda q:str(J[q]['gold']); print(f'  [{nm}] all 4 wrong: right answer beats the chosen one {ci([w(S[q][gg(q)][m],S[q][L[q][0]][m]) for q in bad])}\n     all 4 right: right beats one other option {ci([np.mean([w(S[q][gg(q)][m],S[q][k][m]) for k in S[q] if k!=gg(q)]) for q in ok])}; top pick is another option {np.mean([max(S[q],key=lambda k:S[q][k][m])!=gg(q) for q in ok]):.2f}',flush=True)
