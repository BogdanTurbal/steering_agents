"""Note 41, no API calls."""
import json,collections,numpy as np; from scipy.optimize import minimize; rng=np.random.default_rng(0)
F=json.load(open('feat.json')); a=json.load(open('../laws18_20261231/all.json')); g=a['gold']; ci=lambda v:(lambda v:'%.3f [%.3f, %.3f]'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(3000,len(v)))].mean(1),[2.5,97.5])) if len(v) else '-')(np.array(v,float)); sg=lambda v:(lambda v:'%+.4f [%+.4f, %+.4f]'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5])))(np.array(v,float))
A={'Qwen4':{w['q']:w['l'] for w in a['first'] if None not in w['l']},'Qwen3.8':json.load(open('../laws18_20261231/samples.json'))}; G=collections.defaultdict(list)
for z in map(json.loads,open('../family26_20261231/gemma_mx.jsonl')):
    if z['key'][:3]=='r0|' and z['parsed']: G[z['key'].split('|')[1]].append(z['parsed']['label'])
A['Gemma']={q:v for q,v in G.items() if len(v)==4}; N=['to right','question','center','twin','shared','length','common']; val=lambda q,k,n:F[q][k]['sims'][g[q]] if n=='to right' else F[q][k][n]; w=lambda x,y:float(x>y)+.5*(x==y)
for m,D in A.items():
    R=collections.defaultdict(list); P=collections.defaultdict(list); nq=0
    for q,v in D.items():
        if q not in F: continue
        c=collections.Counter(v); O=[k for k in F[q] if k!=g[q]]; T=[k for k in O if c[k]/len(v)>=.5]; U=[k for k in O if not c[k]]
        if not T or not U: continue
        nq+=1
        for n in N: R[n].append(np.mean([w(val(q,t,n),val(q,u,n)) for t in T for u in U]))
        for n in N[1:]: P[n].append(np.mean([w(F[q][g[q]][n],F[q][t][n]) for t in T]))
    print(f'\n{m}: {nq} questions with a tempting wrong option\n   feature     tempting above ignored       right above tempting')
    for n in N: print(f'   {n:10s} {ci(R[n])}   {ci(P[n]) if n in P else ""}')
    nn=[max((k for k in F[q] if k!=g[q]),key=lambda k:F[q][k]['sims'][g[q]]) for q in D if q in F]; T=[(collections.Counter(v).most_common(1)[0][0],q) for q,v in D.items() if q in F]; W=[(t,q) for t,q in T if t!=g[q]]; print('   top answer wrong:',len(W),'; it is the option closest in meaning to the right one: %.2f (chance 0.11)'%np.mean([t==max(F[q][g[q]]['sims'],key=F[q][g[q]]['sims'].get) for t,q in W]))
D=A['Qwen4']; S=[(q,collections.Counter(v)) for q,v in D.items() if q in F and len(set(v))>1 and g[q] in v]; fo=rng.permutation(len(S))%10; Fs=N[1:]; X=[];Y=[]
mu={n:np.mean([F[q][k][n] for q in F for k in F[q]]) for n in Fs}; sd={n:np.std([F[q][k][n] for q in F for k in F[q]]) for n in Fs}
for q,c in S: K=list(c); X.append(np.array([[c[k]==1,c[k]==2,c[k]==3]+[(F[q][k][n]-mu[n])/sd[n] for n in Fs] for k in K],float)); Y.append(K.index(g[q]))
def cv(cols):
    L=np.zeros(len(S)); H=np.zeros(len(S)); f=lambda p,ii:sum(np.logaddexp.reduce(X[i][:,cols]@p)-(X[i][:,cols]@p)[Y[i]] for i in ii)/len(ii)+.01*p@p
    for h in range(10):
        p=minimize(f,np.zeros(len(cols)),args=(np.where(fo!=h)[0],)).x
        for i in np.where(fo==h)[0]: u=X[i][:,cols]@p; L[i]=np.logaddexp.reduce(u)-u[Y[i]]; H[i]=(u.argmax()==Y[i]) if (np.isclose(u,u.max())).sum()==1 else np.isclose(u[Y[i]],u.max())/np.isclose(u,u.max()).sum()
    return L,H
V=[0,1,2]; b=cv(V); print(f'\nUSE: {len(S)} disagreements with the right answer proposed. Votes only: error {b[0].mean():.4f}, right {b[1].mean():.3f}')
for n,c in [('all six',list(range(3,9)))]+[(n,[3+i]) for i,n in enumerate(Fs)]: l,h=cv(V+c); print(f'   + {n:10s} error lower by {sg(b[0]-l)} | right {sg(h-b[1])}')
