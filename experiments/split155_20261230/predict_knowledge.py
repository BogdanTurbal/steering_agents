"""Does the full V6 model beat the count table when own knowledge is measured with more answers?
Old Qwen3.8 debates on the 100-question test set (V6 coefficients were fitted on 200 OTHER questions) + our Qwen4 debates."""
import gzip,glob,io,contextlib
src=open('predict.py').read().split("q4=[q for q in split")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
NS=300; Rk=[.01,.21,.65,.95,1.]
def simp(g,l0,ans):
    pi=np.array([ans.count(o) for o in A],float)+.25; lp=np.log(pi/pi.sum()); S=np.tile([A.index(x) for x in l0],(NS,1)); g=A.index(g)
    for t in range(5):
        th,ka,la,ta=V1 if t==0 else V2; la=np.array(la); cnt=(S[:,:,None]==np.arange(10)).sum(1); N=np.empty_like(S)
        for i in range(4):
            own=S[:,i,None]==np.arange(10); u=th*lp+ka*own+la[cnt-own]+ta*(np.arange(10)==g); N[:,i]=(u+rng.gumbel(size=u.shape)).argmax(1)
        S=N
    c=(S[:,:,None]==np.arange(10)).sum(1); top=c==c.max(1,keepdims=True); return (top[:,g]/top.sum(1)).mean()
def lab(n):
    d=collections.defaultdict(dict)
    for f in glob.glob(f'../../results/deltaai/runs/{n}/panel/records*.gz'):
        for l in gzip.open(f,'rt'): r=json.loads(l); d[r['run'].split('#')[0]][(r['t']-1,r['phase'].split(':')[0],r['agent'])]=r['parsed'].get('label')
    return d
SC=lab('healthcare_sc20_vote_20261218_005945'); SC={q:[x for x in v.values() if x] for q,v in SC.items()}
runs=['healthcare_vanilla_debate_20261218_005947','healthcare_top_accuracy_debate_20261220_201210','healthcare_ac_greedy_debate_20261220_201210','healthcare_sc_greedy_debate_20261220_201210','healthcare_ac_greedy_debate_anon_20261220_231441','healthcare_prompt_ac_greedy_debate_20261220_233658','healthcare_prompt96_ac_greedy_debate_20261221_013457']
rowsQ=[]
for n in runs:
    d=lab(n); ph=[f'a{i}' for i in range(1,5)]
    for q,v in d.items():
        l0=[v.get((0,'initial',a)) for a in ph]; l5=[v.get((5,'rev',a)) for a in ph]
        if None in l0 or gold[q] not in l0 or len(set(l0))==1: continue
        rowsQ.append((n,q,l0,credit(l5,gold[q])))
def report(nm,R,know):
    y=np.array([r[3] for r in R]); k=np.array([sum(x==gold[r[1]] for x in r[2]) for r in R]); tb=np.array([Rk[i] for i in k]); Q=np.array([r[1] for r in R]); uq=np.unique(Q)
    print(f'{nm}: {len(R)} split debates with right answer proposed, {len(uq)} questions | count table {((tb-y)**2).mean():.3f} | vote stands {np.mean([(credit(r[2],gold[r[1]])-r[3])**2 for r in R]):.3f}')
    for m,f in know.items():
        p=np.array([np.mean([simp(gold[r[1]],r[2],f(r)) for _ in range(3)]) for r in R]); e=(tb-y)**2-(p-y)**2; s={u:e[Q==u] for u in uq}
        b=[np.concatenate([s[u] for u in rng.choice(uq,len(uq))]).mean() for _ in range(2000)]
        print(f'   full model, {m}: {((p-y)**2).mean():.3f} | better than table by {e.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}] | mean predicted {p.mean():.2f} actual {y.mean():.2f}')
sub=lambda n:(lambda r:list(rng.choice(SC[r[1]],n,replace=False)))
report('Qwen3.8 vanilla only',[r for r in rowsQ if r[0]==runs[0]],{'4 answers':sub(4),'20 answers':lambda r:SC[r[1]]})
report('Qwen3.8 all 7 debates',rowsQ,{'4 answers':sub(4),'8 answers':sub(8),'20 answers':lambda r:SC[r[1]]})
d=rows['debate r5 (judge on ties)']; ours=[('q4',q,L0[q],d[q]) for q in split if gold[q] in L0[q] and len(Fr[q])==4]
report('Qwen4 debate',ours,{'4 fresh':lambda r:Fr[r[1]],'4 fresh + 4 round-0':lambda r:Fr[r[1]]+L0[r[1]]})
