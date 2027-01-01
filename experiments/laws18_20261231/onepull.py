"""Do ten different protocols read the same hidden pull? All start from the same first votes (Qwen3.8, 200 questions x 2 runs). Model fitted on debates only; protocol outcomes were never used.
1) agreement between protocols on splits: shared pull vs no shared pull vs measured. 2) accuracy of pooling all protocols = a direct measurement of the ceiling."""
import os
import json,glob,collections,itertools,numpy as np
R=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_'; P='blind_lab corridor_consults courtroom dissent_hearing evidence_board independent_audit mm_conference pairwise_tournament ranked_ballot sealed_appeals'.split(); rng=np.random.default_rng(0)
def read(g):
    L={},{}; gold={}
    for l in open(glob.glob(g+'/panel/decisions.jsonl')[0]):
        r=json.loads(l); d=r['decisions']; gold[r['run']]=r['gold']
        if r['round']==0: L[0][r['run']]=[r['labels'][f'a{i}'] for i in range(1,5)]
        L[1][r['run']]=d.get('protocol') or d.get('plurality')
    return L[0],L[1],gold
f0,deb,gold=read(R+'vanilla_debate_confirm200x2_2*'); F={'debate':deb}
for p in P: a,b,_=read(R+f'vanilla_{p}_200x2_*'); assert a==f0; F[p]=b
S=[k for k in f0 if None not in f0[k] and len(set(f0[k]))>1]; q=np.array([k.split('#')[0] for k in S]); u,ix=np.unique(q,return_inverse=True); I=rng.integers(0,len(u),(5000,len(u))); cn=np.bincount(ix)
def ci(e): e=np.asarray(e,float); s=np.bincount(ix,e); z=s[I].sum(1)/cn[I].sum(1); return '%.3f [%.3f, %.3f]'%(e.mean(),*np.percentile(z,[2.5,97.5]))
def top(h):
    c=collections.Counter(x for x in h if x); m=max(c.values()); return [o for o in c if c[o]==m]
ac={n:np.array([F[n][k]==gold[k] for k in S],float) for n in F}; fv=np.array([(gold[k] in top(f0[k]))/len(top(f0[k])) for k in S]); print(len(S),'splits,',len(u),'questions. First vote',ci(fv),'| missing decisions',{n:sum(F[n][k] is None for k in S) for n in F if any(F[n][k] is None for k in S)})
for n in F: print(f'  {n:20s} right {ci(ac[n])} | minus debate {ci(ac[n]-ac["debate"])} | same final answer as debate {np.mean([F[n][k]==deb[k] for k in S]):.3f} | answer nobody gave first {np.mean([F[n][k] not in f0[k] for k in S]):.3f}')
def sim(pars,shared,reps=400,n=11):
    k1,c1,k2,c2,ta,s=pars; ag=np.zeros(len(S)); acc=np.zeros(len(S)); pool=np.zeros(len(S)); lim=np.zeros(len(S))
    for z,k in enumerate(S):
        O=sorted(set(f0[k])); K=len(O); g=np.array([o==gold[k] for o in O]); e=s*rng.normal(size=(reps,1 if shared else n,K))+ta*g; e=np.broadcast_to(e,(reps,n,K)); a=np.tile([O.index(x) for x in f0[k]],(reps,n,1)); C0=np.eye(K)[a].sum(2)
        for t in range(5): H=np.eye(K)[a]; kk,cc=(k1,c1) if t==0 else (k2,c2); v=kk*H+cc*(H.sum(2,keepdims=True)-H)+e[:,:,None]; a=(v+rng.gumbel(size=v.shape)).argmax(3)
        C=np.eye(K)[a].sum(2)+1e-2*C0+1e-4*rng.random((reps,n,K)); w=C.argmax(2); W=np.eye(K)[w].sum(1); ag[z]=((W*(W-1)).sum(1)/(n*(n-1))).mean(); acc[z]=g[w].mean(); pool[z]=g[(W+1e-3*rng.random(W.shape)).argmax(1)].mean(); lim[z]=g[e[:,0].argmax(1)].mean() if shared else np.nan
    return ag,acc,pool,lim
prs=list(itertools.combinations(P,2)); m=np.mean([[F[a][k]==F[b][k] for k in S] for a,b in prs],0); mi=np.mean([[F[a][k]==F[b][k] for k in S] for a,b in prs if 'ranked_ballot' not in(a,b)],0)
A=sim((1.49,1.42,.91,1.03,.83,1.46),True); B=sim((1.16,1.11,.79,.89,.39,0),False)
print('\nTwo protocols give the same final answer (45 pairs, debate left out): measured',ci(m)); print(f'  model, one shared pull {A[0].mean():.3f} | model, no shared pull {B[0].mean():.3f}'); print('  measured minus shared-pull model',ci(m-A[0]),'| minus no-pull model',ci(m-B[0]))
def pooled(ns):
    o=[]
    for k in S: t=top([F[n][k] for n in ns]); o.append((gold[k] in t)/len(t))
    return np.array(o)
pl=pooled(list(F)); print('\nPooling debate and all ten protocols: right',ci(pl),'| minus debate',ci(pl-ac['debate']),'| minus average protocol',ci(pl-np.mean([ac[n] for n in F],0))); print(f'  model: one debate {A[1].mean():.3f}, pool of 11 {A[2].mean():.3f}, perfect reading {A[3].mean():.3f} | no-pull model: one {B[1].mean():.3f}, pool {B[2].mean():.3f}'); print('  right answer among the first answers',ci([gold[k] in f0[k] for k in S]),'| right in at least one of 11',ci(np.max([ac[n] for n in F],0)))
