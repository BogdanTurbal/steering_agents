"""Note 41, checks A-C. No API calls."""
import json,collections,numpy as np; from scipy.optimize import minimize; rng=np.random.default_rng(0)
sg=lambda v:(lambda v:'%+.3f [%+.3f, %+.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float))
F={'ours':json.load(open('feat.json')),'medqa':json.load(open('feat_medqa.json'))}; a=json.load(open('../laws18_20261231/all.json')); g={'ours':a['gold'],'medqa':{j['id']:j['gold'] for j in map(json.loads,open('../family26_20261231/medqa.jsonl'))}}; w=lambda x,y:float(x>y)+.5*(x==y)
print('A. right option above a wrong one, all wrong options, no model answers (0 = no link, shown minus 0.5)')
for s in F:
    for n in('question','center','length'): print(f'   {s:6s}{n:9s}',sg([np.mean([w(F[s][q][g[s][q]][n],F[s][q][k][n]) for k in F[s][q] if k!=g[s][q]])-.5 for q in F[s]]))
    print(f'   {s}: picking the option LEAST close to the question is right %.3f, MOST close %.3f, chance %.3f'%(np.mean([min(F[s][q],key=lambda k:F[s][q][k]['question'])==g[s][q] for q in F[s]]),np.mean([max(F[s][q],key=lambda k:F[s][q][k]['question'])==g[s][q] for q in F[s]]),1/len(next(iter(F[s].values())))))
tie=lambda h,y:(lambda c:(c[y]==max(c.values()))/sum(x==max(c.values()) for x in c.values()))(collections.Counter(h))
def prep(s,q,l): c=collections.Counter(l); K=list(c); return K,np.array([[c[k]==1,c[k]==2,c[k]==3,F[s][q][k]['question']*10,np.log(F[s][q][k]['length'])] for k in K],float)
def fit(R,cols):
    R=[(X[:,cols],y) for X,y in R if y is not None]; return minimize(lambda p:sum(np.logaddexp.reduce(X@p)-(X@p)[y] for X,y in R)/len(R)+.01*p@p,np.zeros(len(cols))).x
def pick(X,y,p,cols): u=X[:,cols]@p; b=np.isclose(u,u.max()); return 0. if y is None else float(b[y])/b.sum()
def load(s,D): o=[]; [o.append((q,H,K,X,K.index(g[s][q]) if g[s][q] in K else None)) for q,H in D for K,X in [prep(s,q,H[0])]]; return o
W=load('ours',[(w_['q'],w_['H']) for w_ in a['deb'] if w_['plain'] and w_['model']=='Qwen4' and None not in w_['H'][-1] and len(set(w_['H'][0]))>1 and w_['q'] in F['ours']]); fo=rng.permutation(len(W))%10; C=[0,1,2,3]; H=np.zeros(len(W))
H2=np.zeros(len(W))
for h in range(10):
    p=fit([(r[3],r[4]) for r,f in zip(W,fo) if f!=h],C); p2=fit([(r[3],r[4]) for r,f in zip(W,fo) if f!=h],[0,1,2,3,4])
    for i in np.where(fo==h)[0]: H[i]=pick(W[i][3],W[i][4],p,C); H2[i]=pick(W[i][3],W[i][4],p2,[0,1,2,3,4])
v=np.array([tie(r[1][0],g['ours'][r[0]]) for r in W]); d=np.array([tie(r[1][-1],g['ours'][r[0]]) for r in W]); print(f'\nB. Qwen4 splits {len(W)}: vote {v.mean():.3f}, debate {d.mean():.3f}, votes+closeness {H.mean():.3f}, +length {H2.mean():.3f}\n   minus vote {sg(H-v)}\n   minus debate {sg(H-d)}')
# closeness added to the final votes of debate
WF=[(r[0],r[1],*(lambda K,X:(K,X,K.index(g['ours'][r[0]]) if g['ours'][r[0]] in K else None))(*(lambda K,X:(K,np.column_stack([[collections.Counter(r[1][-1])[k] for k in K],X])))(r[2],r[3]))) for r in W]; C3=[0,1,2,3,4]; T=np.zeros(len(W)); 
for h in range(10):
    p=fit([(r[3],r[4]) for r,f in zip(WF,fo) if f!=h],C3)
    for i in np.where(fo==h)[0]: T[i]=pick(WF[i][3],WF[i][4],p,C3)
print(f'   debate result + first votes + closeness {T.mean():.3f}, minus debate {sg(T-d)}')
p=fit([(r[3],r[4]) for r in W],C); print('\nC. weights from Qwen4 (1, 2, 3 votes, closeness x10):',p.round(2)); R0=collections.defaultdict(dict)
def gem(fs,s):
    L=collections.defaultdict(dict)
    for f in fs:
        for z in map(json.loads,open('../family26_20261231/'+f)):
            k=z['key'].split('|')
            if z['parsed']: L[k[1] if k[0]=='r0' else k[0]].setdefault(1 if k[0]=='r0' else int(k[1]),{})[k[2]]=z['parsed']['label']
    o=[]
    for q,r in L.items():
        if len(r.get(1,{}))<4 or len(set(r[1].values()))==1 or q not in F[s]: continue
        last=r[1]
        for t in range(2,7):
            if len(r.get(t,{}))==4: last=r[t]
        o.append((q,[list(r[1].values()),list(last.values())]))
    return o
q3={}
for w_ in a['deb']:
    if w_['plain'] and w_['model']=='Qwen3.8' and len(w_['H'][0])==4 and None not in w_['H'][-1]+w_['H'][0] and len(set(w_['H'][0]))>1 and w_['q'] in F['ours']: q3.setdefault(w_['q'],[]).append(w_['H'])
SETS=[('Qwen3.8, ours','ours',[(q,h) for q,hs in q3.items() for h in hs]),('Gemma, ours','ours',gem(['gemma_mx.jsonl'],'ours')),('Gemma, MedQA','medqa',gem(['gemma_medqa.jsonl','gemma_medqa2.jsonl'],'medqa'))]
for n,s,D in SETS:
    Z=load(s,D); B=collections.defaultdict(list); [B[r[0]].append((pick(r[3],r[4],p,C),tie(r[1][0],g[s][r[0]]),tie(r[1][-1],g[s][r[0]]))) for r in Z]; M=np.array([np.mean(x,0) for x in B.values()]); print(f'   {n}: {len(M)} questions, vote {M[:,1].mean():.3f} debate {M[:,2].mean():.3f} votes+closeness {M[:,0].mean():.3f} | minus vote {sg(M[:,0]-M[:,1])} | minus debate {sg(M[:,0]-M[:,2])}')
