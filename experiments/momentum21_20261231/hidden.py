"""1) Momentum in saved debates with reasons vs with peers' reasons hidden (own reason still visible), same 155 questions and first answers. 2) Is there room for a better formula: boosted trees on all features vs the simple rule."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('leak.py').read().split("if __name__")[0])
import warnings; warnings.filterwarnings('ignore')
b='../split155_20261230/'; r0={}; F={}; Lb={}
for l in open('../recognition_qwen4_20261230/records.jsonl'):
    r=json.loads(l); k=r['key'].split('|')
    if k[0]=='r0': r0[(k[1],k[2])]=r.get('parsed') or {}
for d,p in((F,'debate'),(Lb,'labels')):
    for l in open(b+p+'.jsonl'): r=json.loads(l); d[r['key']]=r.get('parsed') or {}
qs=sorted({k.split('#')[0] for k in F}); AG=['a1','a2','a3','a4']
def st_(d,ph):
    o=[]
    for q in qs:
        R=[[r0.get((q,g),{}) for g in AG]]+[[d.get(f'{q}#t0|{t}|rev:{ph}|{g}',{}) for g in AG] for t in range(2,7)]; L=[[x.get('label') for x in y] for y in R]
        for t in range(1,5):
            if None in L[t] or None in L[t+1] or None in L[t-1] or len(set(L[t]))==1: continue
            o.append(dict(q=q,t=t,now=L[t],prev=L[t-1],next=L[t+1],rat=[x.get('rationale') or '' for x in R[t]]))
    return o
A,B=st_(F,'debate'),st_(Lb,'labels'); T={}
for n,S in(('with reasons',A),("peers' reasons hidden",B)):
    X,M,Y,Q=build(S); T[n]=(X,M,Y,Q); report(f'saved debates, {n} ({len(S)} split rounds)',(X,M,Y,Q),{k:MO[k] for k in('votes','votes + gain')})
    two=[(s,[o for o in set(s['now']) if s['now'].count(o)>s['prev'].count(o)]) for s in S if sorted(collections.Counter(s['now']).values())==[2,2]]; two=[(s,u[0]) for s,u in two if len(u)==1]; v=[np.mean([x==u for x in s['next']]) for s,u in two]; J=rng.integers(0,len(v),(10000,len(v))); print('  2-2 with one riser: share to the riser %.3f [%.3f, %.3f], %d cases on %d questions'%(np.mean(v),*np.percentile(np.array(v)[J].mean(1),[2.5,97.5]),len(v),len({s['q'] for s,_ in two})))
c=[0,1,2]; u=np.array(qs); ro={n:{q:np.where(T[n][3]==q)[0] for q in qs} for n in T}; g=lambda n,i:fit(T[n][0][i][...,c],T[n][1][i],T[n][2][i]); D=[]
for _ in range(300): k=rng.choice(u,len(u)); i,j=[np.concatenate([ro[n][q] for q in k]).astype(int) for n in T]; D.append(g("with reasons",i)-g("peers' reasons hidden",j))
al=[np.arange(len(T[n][2])) for n in T]; d=g("with reasons",al[0])-g("peers' reasons hidden",al[1]); D=np.array(D); print('\nwith minus hidden: '+' | '.join('%s %+.2f [%+.2f, %+.2f]'%(NM[j],d[j],*np.percentile(D[:,j],[2.5,97.5])) for j in c))
from sklearn.ensemble import HistGradientBoostingClassifier as GB
X,M,Y,Q=build([s for s in ST if s['M']=='Qwen4']); uu=np.unique(Q); f=np.array([dict(zip(uu,rng.permutation(len(uu))%10))[q] for q in Q]); Z=np.concatenate([X,(X*M[...,None]).max(1,keepdims=True).repeat(4,1),(X*M[...,None]).sum(1,keepdims=True).repeat(4,1)],-1)
def tree(cols):
    e=np.zeros(len(Y))
    for h in range(10):
        a,b_=f!=h,f==h; m=M[a]>0; y=(np.arange(4)[None]==Y[a][:,None])[m]; s=np.zeros((b_.sum(),4))
        for sd in range(4): s+=GB(max_depth=3,learning_rate=.05,max_iter=80,min_samples_leaf=30,l2_regularization=5,random_state=sd).fit(Z[a][m][:,cols],y).decision_function(Z[b_].reshape(-1,Z.shape[2])[:,cols]).reshape(-1,4)/4
        s=np.where(M[b_]>0,s,-1e9); s-=s.max(1,keepdims=True); e[b_]=-(s[np.arange(b_.sum()),Y[b_]]-np.log(np.exp(s).sum(1)))
    return e
lin=np.zeros(len(Y))
for h in range(10): lin[f==h]=nl(fit(X[f!=h][...,c],M[f!=h],Y[f!=h]),X[f==h][...,c],M[f==h],Y[f==h])
bi=[np.concatenate([np.where(Q==q)[0] for q in rng.choice(uu,len(uu))]) for _ in range(1000)]
for nm,cs in(('votes and gain',[0,1,2]),('all nine, wording included',list(range(9)))): cs=[k+9*z for z in range(3) for k in cs]; e=tree(cs); q=lin-e; print(f'room for a better formula: boosted trees on {nm}: error {e.mean():.4f}, simple rule {lin.mean():.4f}, trees better by {q.mean():+.4f} [%+.4f, %+.4f]'%tuple(np.percentile([q[i].mean() for i in bi],[2.5,97.5])))
