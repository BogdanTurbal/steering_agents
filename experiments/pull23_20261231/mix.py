"""Does mixing models beat more samples of one model? Majority vote (ties shared) over n answers, all from one model or half and half. Questions with saved answers of both. Bootstrap by question."""
import json,glob,collections,numpy as np; from runs import B; rng=np.random.default_rng(0)
A=json.load(open('../laws18_20261231/all.json')); G=A['gold']; S3=collections.defaultdict(list); S4=collections.defaultdict(list)
for f in glob.glob(B+'sc20_vote_*')+glob.glob(B+'vanilla_debate_2*')+glob.glob(B+'r5_4agents*')+glob.glob(B+'r5_test*')+glob.glob(B+'r10_transcript*')+glob.glob(B+'vanilla_debate_confirm*'):
    for l in open(f+'/panel/decisions.jsonl'):
        r=json.loads(l)
        if r['round']==0: S3[r['id']]+=[x for a,x in r['labels'].items() if x and not('vanilla_debate_confirm' in f and a in('a1','a2','a3','a4') and 'repeat' not in f)]
for f in glob.glob(B+'r10_qwen4*'):
    for l in open(f+'/panel/decisions.jsonl'):
        r=json.loads(l)
        if r['round']==0: S4[r['id']]+=[x for x in r['labels'].values() if x]
for w in A['first']: S4[w['q']]+=w['l']
Q=[q for q in S3 if len(S4.get(q,[]))>=4 and len(S3[q])>=8]; Q8=[q for q in Q if len(S4[q])>=8]
def vote(n3,n4,Q,rep=400):
    o=[]
    for q in Q:
        s=0
        for _ in range(rep): v=[S3[q][i] for i in rng.permutation(len(S3[q]))[:n3]]+[S4[q][i] for i in rng.permutation(len(S4[q]))[:n4]]; c=collections.Counter(v); m=max(c.values()); s+=(c[G[q]]==m)/sum(x==m for x in c.values())
        o.append(s/rep)
    return np.array(o)
ci=lambda d:'%+.3f [%+.3f, %+.3f]'%(d.mean(),*np.percentile(d[rng.integers(0,len(d),(5000,len(d)))].mean(1),[2.5,97.5]))
def show(Q,name,combos):
    V={c:vote(*c,Q) for c in combos}; print(f'\n{name}: {len(Q)} questions'); [print(f'  {a} x Qwen3.8 + {b} x Qwen4: right {v.mean():.3f}') for (a,b),v in V.items()]; return V
V=show(Q,'all shared questions',[(1,0),(0,1),(4,0),(0,4),(2,2),(8,0),(4,4)]); print('  2+2 against 4 of Qwen3.8',ci(V[(2,2)]-V[(4,0)]),'| against 4 of Qwen4',ci(V[(2,2)]-V[(0,4)]),'\n  4+4 against 8 of Qwen3.8',ci(V[(4,4)]-V[(8,0)]))
H=[q for q in Q if .2<np.mean([collections.Counter(S3[q]).most_common(1)[0][1]/len(S3[q])])<.8 or len(set(S4[q]))>1]; V=show(H,'hard questions (a model disagrees with itself)',[(4,0),(0,4),(2,2),(8,0),(4,4)]); print('  2+2 against 4 of Qwen3.8',ci(V[(2,2)]-V[(4,0)]),'| against 4 of Qwen4',ci(V[(2,2)]-V[(0,4)]),'\n  4+4 against 8 of Qwen3.8',ci(V[(4,4)]-V[(8,0)]))
V=show(Q8,'questions with 8+ answers of each',[(8,0),(0,8),(4,4),(20,0)]); print('  4+4 against 8 of Qwen3.8',ci(V[(4,4)]-V[(8,0)]),'| against 8 of Qwen4',ci(V[(4,4)]-V[(0,8)]))
t3,t4=[{q:collections.Counter(S[q]).most_common(1)[0][0] for q in Q} for S in(S3,S4)]; w3=[q for q in Q if t3[q]!=G[q]]; print('\nboth right %.3f, only Qwen3.8 %.3f, only Qwen4 %.3f, both wrong %.3f; when both are wrong they name the same wrong answer %.2f'%(np.mean([t3[q]==G[q]==t4[q] for q in Q]),np.mean([t3[q]==G[q]!=t4[q] for q in Q]),np.mean([t4[q]==G[q]!=t3[q] for q in Q]),np.mean([t3[q]!=G[q]!=t4[q] for q in Q]),np.mean([t3[q]==t4[q] for q in Q if t3[q]!=G[q]!=t4[q]])))
