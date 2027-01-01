"""Gemini ideas on Q3: A favourite answer vs debate, B truth weight after controlling for the prior, C tie-breaking, D same protocol vs different protocol, E stability under rewording."""
import os
import json,glob,collections,itertools,numpy as np
from scipy.optimize import minimize
R=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_'; rng=np.random.default_rng(0); AZ='ABCDEFGHIJ'
P='blind_lab corridor_consults courtroom dissent_hearing evidence_board independent_audit mm_conference pairwise_tournament ranked_ballot sealed_appeals'.split()
def rd(n):
    L=collections.defaultdict(dict); D=collections.defaultdict(dict); G={}
    for l in open(glob.glob(R+n)[0]+'/panel/decisions.jsonl'): r=json.loads(l); L[r['run']][r['round']]=r['labels']; D[r['run']][r['round']]=r['decisions'].get('protocol') or r['decisions'].get('plurality'); G[r['id']]=r['gold']
    return L,D,G
v1,d1,G=rd('vanilla_debate_confirm200x2_2*/'); v2,d2,_=rd('vanilla_debate_confirm_repeat2_200x2_2*/'); sc,_,_=rd('sc20_vote_confirm200x2_2*/'); qs=sorted(G); qi={q:i for i,q in enumerate(qs)}
same=np.mean([sc[k][0].get(f'a{i}')==v1[k][0].get(f'a{i}') for k in v1 for i in range(1,5)]); fr=collections.defaultdict(list)
for k in sc: fr[k.split('#')[0]]+=[x for a,x in sc[k][0].items() if x and a not in('a1','a2','a3','a4')]
print('sc20 agents 1-4 equal the debate first votes: %.2f (left out of fresh samples); fresh samples per question %.0f'%(same,np.mean([len(x) for x in fr.values()])))
pf={q:np.array([(fr[q].count(o)+.5)/(len(fr[q])+5) for o in AZ]) for q in qs}
def cred(w,g): w=np.asarray(w,float); t=w>=w.max()-1e-9; return t[AZ.index(g)]/t.sum()
def cnt(h): return np.array([sum(x==o for x in h) for o in AZ],float)
def boot(e,q,f=np.mean,n=4000):
    e=np.asarray(e,float); ix=np.array([qi[x] for x in q]); u,ix=np.unique(ix,return_inverse=True); s=np.bincount(ix,e); c=np.bincount(ix); I=rng.integers(0,len(u),(n,len(u))); return '%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(s[I].sum(1)/c[I].sum(1),[2.5,97.5]))
W=[]
for V in(v1,v2):
    for k in V:
        H=[[V[k][t].get(f'a{i}') for i in range(1,5)] for t in range(6)]
        if None not in H[0]: W.append((k.split('#')[0],H))
S=[(q,H) for q,H in W if len(set(H[0]))>1]; Q=[q for q,_ in S]; f0=np.array([cred(cnt(H[0]),G[q]) for q,H in S]); r1=np.array([cred(cnt(H[1]),G[q]) for q,H in S]); r5=np.array([cred(cnt(H[5]),G[q]) for q,H in S])
fav=np.array([cred(pf[q]*(cnt(H[0])>0),G[q]) for q,H in S]); fa=np.array([cred(pf[q],G[q]) for q,H in S]); tb=np.array([cred(cnt(H[0])+pf[q]*(cnt(H[0])>0)*.9,G[q]) for q,H in S])
print(f'\nA. {len(S)} splits, {len(set(Q))} questions. first vote {f0.mean():.3f} | round 1 {r1.mean():.3f} | round 5 {r5.mean():.3f} | favourite of fresh samples: any {fa.mean():.3f}, among first answers {fav.mean():.3f} | first vote, ties broken by favourite {tb.mean():.3f}'); print('   favourite among first answers minus round 5',boot(fav-r5,Q),'| tie-break minus round 1',boot(tb-r1,Q))
fl=[(q,AZ[int(np.argmax(pf[q]*(cnt(H[0])>0)))],max(AZ,key=lambda o:cnt(H[5])[AZ.index(o)]),G[q]) for q,H in S]; di=[x for x in fl if x[1]!=x[2]]; print(f'   debate ends away from the favourite in {len(di)} splits: favourite right {np.mean([x[1]==x[3] for x in di]):.3f}, debate right {np.mean([x[2]==x[3] for x in di]):.3f}, difference {boot([(x[2]==x[3])*1.-(x[1]==x[3]) for x in di],[x[0] for x in di])}')
row=[]
for q,H in S:
    O=sorted(set(H[0]))
    for i in range(4):
        if H[1][i] in O: row.append((q,[[H[0][i]==o,sum(H[0][j]==o for j in range(4) if j!=i),o==G[q],np.log(pf[q][AZ.index(o)])] for o in O],O.index(H[1][i])))
X=np.zeros((len(row),4,4)); M=np.zeros((len(row),4)); y=np.array([r[2] for r in row]); rq=np.array([r[0] for r in row])
for z,r in enumerate(row): X[z,:len(r[1])]=r[1]; M[z,:len(r[1])]=1
def cl(X,M,y,l=.001):
    def f(p): u=np.where(M>0,X@p,-1e9); u=u-u.max(1,keepdims=True); e=np.exp(u); s=e.sum(1); Pp=e/s[:,None]; r=np.arange(len(y)); return -(u[r,y]-np.log(s)).mean()+l*p@p,-(X[r,y]-(Pp[...,None]*X).sum(1)).mean(0)+2*l*p
    return minimize(f,np.zeros(X.shape[2]),jac=True,method='BFGS').x
uq=np.unique(rq); ro={q:np.where(rq==q)[0] for q in uq}; B0=[];B1=[]
for _ in range(200): i=np.concatenate([ro[q] for q in rng.choice(uq,len(uq))]); B0.append(cl(X[i][...,:3],M[i],y[i])); B1.append(cl(X[i],M[i],y[i]))
B0,B1=np.array(B0),np.array(B1); c=lambda b:'[%.2f, %.2f]'%tuple(np.percentile(b,[2.5,97.5])); a,b=cl(X[...,:3],M,y),cl(X,M,y); print('\nB. agent moves in round 1: right-answer weight %.2f %s -> %.2f %s after adding the favourite (its weight %.2f %s); peer weight %.2f -> %.2f %s'%(a[2],c(B0[:,2]),b[2],c(B1[:,2]),b[3],c(B1[:,3]),a[1],b[1],c(B1[:,1])))
sh=['-'.join(map(str,sorted(collections.Counter(H[0]).values(),reverse=True))) for _,H in S]; print('\nC. gain round 1 minus first vote (ties counted as a fair share)'); 
for s in('3-1','2-2','2-1-1','1-1-1-1'): i=[j for j in range(len(S)) if sh[j]==s]; print(f'   {s:8s} n={len(i):3d} first {f0[i].mean():.3f} gain {boot((r1-f0)[i],[Q[j] for j in i])} | round 5 gain {boot((r5-f0)[i],[Q[j] for j in i])}')
F={'debate':{k:d1[k][5] for k in d1}}
for p in P: _,d,_=rd(f'vanilla_{p}_200x2_*/'); F[p]={k:d[k][max(d[k])] for k in d}
sp={k for k in v1 if len({x for x in v1[k][0].values() if x})>1}; bq=[q for q in qs if f'{q}#t0' in sp and f'{q}#t1' in sp]; N=list(F); T0,T1='#t0','#t1'
sm=[np.mean([F[n][q+T0]==F[n][q+T1] for n in N]) for q in bq]; df=[np.mean([F[a][q+T0]==F[b][q+T1] for a in N for b in N if a!=b]) for q in bq]; sr=[np.mean([F[a][q+t]==F[b][q+t] for a,b in itertools.combinations(N,2) for t in(T0,T1)]) for q in bq]
print(f'\nD. {len(bq)} questions split in both runs. Same final answer: same protocol, other first votes {boot(sm,bq)} | different protocol, other first votes {boot(df,bq)} | different protocol, same first votes {boot(sr,bq)}\n   same protocol minus different protocol (both with other first votes) {boot(np.array(sm)-np.array(df),bq)} | sharing the first votes adds {boot(np.array(sr)-np.array(df),bq)}')
names=['vanilla_debate_confirm200x2_2*/','prompt_ac_greedy_debate_confirm200x2_2*/']+[f'r0_{n}_200x2_2*/' for n in 'eliminate_to_two evidence_only if_wrong three_correct trap_half two_correct_distinct two_correct_duel two_correct_keep_pool two_correct_pro_con two_probabilities'.split()]; C=np.zeros((len(names),2,len(qs),10))
for a,n in enumerate(names):
    L,_,_=rd(n)
    for k in L: q,t=k.split('#t'); C[a,int(t),qi[q]]=cnt(L[k][0].values())
s_=C/np.maximum(C.sum(-1,keepdims=True),1); m=s_.mean((0,1)); Vb=s_.mean(1).var(0,ddof=1)-((s_[:,0]-s_[:,1])**2).mean(0)/4; g=np.array([AZ.index(G[q]) for q in qs]); lm=np.log((C.sum((0,1))+.5)/(C.sum((0,1,3))[:,None]+5)); gm=np.log((C.sum(1)+.25)/(C.sum((1,3))[...,None]+2.5)).mean(0); MM=(C.sum((0,1))>0)*1.; hv=MM[np.arange(len(qs)),g]>0; Vz=Vb/Vb[MM>0].std(); fq=np.array([np.log(pf[q]) for q in qs])
print(f'\nE. {len(names)} first-round prompts x 2 runs. favourite over all prompts right {np.mean([cred(m[i],G[q]) for i,q in enumerate(qs)]):.3f}, plain fresh favourite {np.mean([cred(pf[q],G[q]) for q in qs]):.3f}, steady favourite (average log share) {np.mean([cred(gm[i],G[q]) for i,q in enumerate(qs)]):.3f}')
for nm,Xf in(('popularity + instability',np.stack([lm,Vz],-1)),('popularity + instability + size term',np.stack([lm,Vz,m*(1-m)*10],-1)),('plain favourite + gain under rewording',np.stack([fq,lm-fq],-1))):
    w=cl(Xf[hv],MM[hv],g[hv]); hi=np.where(hv)[0]; B=np.array([cl(Xf[i],MM[i],g[i]) for i in(rng.choice(hi,len(hi)) for _ in range(300))]); fo=rng.permutation(len(qs))%10; e=np.zeros(len(qs))
    for h in range(10): t=hv&(fo!=h); ww=cl(Xf[t],MM[t],g[t]); e[fo==h]=[cred(np.where(MM[i]>0,Xf[i]@ww,-99),G[qs[i]]) for i in np.where(fo==h)[0]]
    print(f'   {nm}: '+', '.join('%.2f %s'%(w[j],c(B[:,j])) for j in range(len(w))),'| held-out right %.3f, minus popularity %s'%(e.mean(),boot(e-np.array([cred(m[i],G[q]) for i,q in enumerate(qs)]),qs)))
