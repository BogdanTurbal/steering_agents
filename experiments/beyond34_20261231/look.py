"""C. Keyword search (BM25) in 18 textbooks. For each option: best passage that fits both the question and the option. No AI model."""
import json,glob,re,collections,time,sys,numpy as np; from scipy import sparse; rng=np.random.default_rng(0); t0=time.time()
STOP=set('the a an of and or in to is are was were be been with for on at by from as that this which following most likely patient year old his her he she it has have had not no what would best next step who than after before all but its per their there these those during into about does do can may will if'.split())
def tk(s): return [w[:-1] if len(w)>4 and w[-1]=='s' and w[-2]!='s' else w for w in re.findall(r'[a-z0-9]+',s.lower()) if len(w)>1 and w not in STOP]
T=[json.loads(l)['content'] for f in sorted(glob.glob('books/*.jsonl')) for l in open(f)]; V={}; r=[];c=[];x=[];dl=[]
for i,t in enumerate(T):
    k=collections.Counter(tk(t)); dl.append(sum(k.values()))
    for w,n in k.items(): r.append(V.setdefault(w,len(V))); c.append(i); x.append(n)
dl=np.array(dl,float); r=np.array(r); c=np.array(c); x=np.array(x,float); N=len(T); df=np.bincount(r,minlength=len(V)); idf=np.log(1+(N-df+.5)/(df+.5)); x=idf[r]*x*2.2/(x+1.2*(.25+.75*dl[c]/dl.mean())); M=sparse.csr_matrix((x.astype(np.float32),(r,c)),shape=(len(V),N)); mxw=2.2*idf
print(f'{N} passages, {len(V)} words, index {time.time()-t0:.0f}s',flush=True)
def sc(s): 
    ix=[V[w] for w in set(tk(s)) if w in V]; return (np.asarray(M[ix].sum(0)).ravel(),mxw[ix].sum()) if ix else (np.zeros(N,np.float32),1.)
def options(item):
    q=item['question']; stem,_,ch=q.partition('\nAnswer Choices:'); o=item.get('options') or dict((a,b.strip()) for a,b in re.findall(r'\(([A-J])\) (.*?)(?= \([A-J]\) |$)',ch.strip(),re.S)); return stem,o
def score(item):
    stem,O=options(item); a,am=sc(stem); top=np.argpartition(-a,200)[:200]; R={}
    for k,o in O.items():
        b,bm=sc(o); R[k]=(float((a/a.max()+b/bm).max()),float((b[top]/bm+a[top]/a.max()).max()),float((a/a.max()*b/bm).max()))
    return R
def rows(f,ids):
    ids=set(ids); return {str(j['id']):j for j in map(json.loads,open(f)) if str(j['id']) in ids}
ci=lambda v:(lambda v:'%.3f [%.3f, %.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float)) if len(v) else '-'
def rd(fs):
    d=collections.defaultdict(dict)
    for f in fs:
        for l in open(f):
            z=json.loads(l); k=z['key'].split('|')
            if k[0]=='r0' and z['parsed']: d[k[1]][k[2]]=z['parsed']['label']
    return {q:list(v.values()) for q,v in d.items() if len(v)==4}
def report(name,J,L):
    S={}; t=time.time()
    for q in L: S[q]=score(J[q]['input'])
    json.dump(S,open('scores_'+name.split()[0]+'.json','w')); print(f'\n{name}: {len(L)} questions, {time.time()-t:.0f}s'); g={q:str(J[q]['gold']) for q in L}
    for m,nm in enumerate(('any passage, sum','top 200 for the question','any passage, product')):
        pick=lambda q:max(S[q],key=lambda k:S[q][k][m]); un={q:v[0] for q,v in L.items() if len(set(v))==1}; bad=[q for q in un if un[q]!=g[q]]; ok=[q for q in un if un[q]==g[q]]; w=lambda a,b:float(a>b)+.5*(a==b)
        print(f'  [{nm}] search alone picks right {ci([pick(q)==g[q] for q in L])} (chance {np.mean([1/len(S[q]) for q in L]):.2f})\n     all 4 wrong: right answer beats the chosen one {ci([w(S[q][g[q]][m],S[q][un[q]][m]) for q in bad])}\n     all 4 right: right answer beats one other option {ci([np.mean([w(S[q][g[q]][m],S[q][k][m]) for k in S[q] if k!=g[q]]) for q in ok])}; search top pick is another option {np.mean([pick(q)!=g[q] for q in ok]):.2f}',flush=True)
F='../family26_20261231/'
if sys.argv[1]=='medqa': L=rd([F+'gemma_medqa.jsonl',F+'gemma_medqa2.jsonl']); report('MedQA (Gemma panels)',rows(F+'medqa.jsonl',L),L)
else:
    X={w['q']:w['l'] for w in json.load(open('../laws18_20261231/all.json'))['first']}; G=json.load(open('../laws18_20261231/all.json'))['gold']; un=[q for q in X if len(set(X[q]))==1]; bad=[q for q in un if X[q][0]!=G[q]]; ok=[q for q in un if X[q][0]==G[q]]; k=250; L={q:X[q] for s in(bad,ok) for q in rng.permutation(s)[:k]}; report('Ours (Qwen4 panels, half wrong by choice)',rows('../../data/demian/healthcare/data.jsonl',L),L)
