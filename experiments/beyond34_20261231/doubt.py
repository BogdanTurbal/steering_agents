"""B. Forced doubt on panels that all agreed at the start. Bohdan's saved protocol runs, Qwen3.8, 200 questions x 2."""
import os
import json,glob,collections,numpy as np; rng=np.random.default_rng(0); B=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_'
def ld(f):
    d=collections.defaultdict(dict)
    for l in open(f): r=json.loads(l); d[r['run']][r['round']]=r
    return d
def boot(rows,f):
    q=sorted({r[0] for r in rows}); ix={x:i for i,x in enumerate(q)}; M=np.zeros((len(q),2))
    for r in rows: M[ix[r[0]]]+=(f(r),1)
    J=rng.integers(0,len(q),(4000,len(q))); b=M[J].sum(1); return '%+.3f [%+.3f, %+.3f]'%(M[:,0].sum()/M[:,1].sum(),*np.percentile(b[:,0]/b[:,1],[2.5,97.5]))
P=['debate_confirm200x2','debate_confirm_repeat2_200x2']+[p+'_200x2' for p in 'dissent_hearing courtroom sealed_appeals mm_conference pairwise_tournament independent_audit evidence_board blind_lab corridor_consults ranked_ballot'.split()]; allr=[]
print('%-34s %5s %5s | %-14s %-14s | net gain on agreed panels'%('protocol','agree','right','wrong->right','right->wrong'))
for s in('vanilla_','if_wrong_'):
    for p in P:
        for f in glob.glob(B+s+p+'_2*/panel/decisions.jsonl'):
            X=[]
            for k,v in ld(f).items():
                a=v[0]; z=v[max(v)]; L=[x for x in a['labels'].values() if x]
                if len(L)<4 or len(set(L))>1: continue
                c=z['correct']; e=c.get('protocol',c.get('vote_then_judge')); X.append((a['id'],L[0]==a['gold'],bool(e)))
            if not X: continue
            w=[x for x in X if not x[1]]; r=[x for x in X if x[1]]; print('%-34s %5d %5.2f | %3d of %3d     %3d of %3d     | %s'%(s+p,len(X),len(r)/len(X),sum(x[2] for x in w),len(w),sum(not x[2] for x in r),len(r),boot(X,lambda x:x[2]-x[1])),flush=True)
            if 'debate' not in p: allr+=X
w=[x for x in allr if not x[1]]; r=[x for x in allr if x[1]]; print('all protocols together: repaired %d of %d (%.3f), broken %d of %d (%.3f), net %s'%(sum(x[2] for x in w),len(w),np.mean([x[2] for x in w]),sum(not x[2] for x in r),len(r),np.mean([not x[2] for x in r]),boot(allr,lambda x:x[2]-x[1])))
S=json.load(open('../laws18_20261231/samples.json')); G=json.load(open('../laws18_20261231/all.json'))['gold']; pr=[];sec=[];sh=[]
for q,v in S.items():
    c=collections.Counter(v); n=len(v); g=G[q]
    for a,m in c.items():
        p=np.prod([(m-i)/(n-i) for i in range(4)]) if m>=4 else 0
        if a!=g and p>0: o=[x for x in c if x!=a]; m2=max([c[x] for x in o] or [0]); pr.append(p); sec.append((c[g]==m2 and m2>0)/max(1,sum(c[x]==m2 for x in o)) if o else 0); sh.append(c[g]>0)
pr=np.array(pr)/sum(pr); print('4 agree on a wrong answer: right answer appears at all in the 20-40 other answers %.2f; is the runner-up %.2f'%(pr@np.array(sh,float),pr@np.array(sec,float)))
