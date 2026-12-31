"""Are the inputs the limit? Search data only (experiment 11's questions are not touched). (1) flexible model vs simple formula on the same inputs. (2) new inputs from saved round-0 replies."""
import json,re,collections,numpy as np,feat,warnings
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier as GB, RandomForestClassifier as RF
warnings.filterwarnings('ignore'); K=6; rng=np.random.default_rng(0); S=json.load(open('search_items.json')); R={}
for p in('../recognition_qwen4_20261230/records.jsonl','../confirm31_20261230/records.jsonl'):
    for l in open(p):
        r=json.loads(l)
        if r['key'].startswith('r0|'): R[r['key']]=r
print('reply has reasoning text:',np.mean([bool(r.get('think')) for r in R.values()]).round(2)); HG=re.compile(r"\b(however|maybe|perhaps|alternatively|wait|hmm|not sure|unclear|could be|might|although|but)\b",re.I)
def txt(q,i):
    r=R[f'r0|{q}|a{i+1}']; t=r.get('think') or ''; a=(r['parsed'] or {}).get('rationale') or ''; n=max(1,len(t.split())); return [np.log(max(1,r['out'])),100*len(HG.findall(t))/n,len(a.split())/10,len(re.findall(r'\d',a))/5,len(HG.findall(a))]
TX=['log tokens','hedging in reasoning','argument length','numbers in argument','hedging in argument']
it={w['q']:w for w in S}; uq=sorted(it); fo=dict(zip(rng.permutation(uq),np.arange(len(uq))%10))
def cl(X,y,m,tr,te,l2=.02):   # conditional logit
    sd=X[tr][m[tr]>0].std(0)+1e-9; Z=X/sd
    def f(b): s=np.where(m[tr]>0,Z[tr]@b,-1e9); mx=s.max(1,keepdims=True); p=np.exp(s-mx); z=p.sum(1); p/=z[:,None]; return (np.log(z)+mx[:,0]-(np.where(m[tr]>0,s,0)*y[tr]).sum(1)).mean()+l2*b@b,((p-y[tr])[...,None]*Z[tr]).sum((0,1))/tr.sum()+2*l2*b
    b=minimize(f,np.zeros(X.shape[2]),jac=True).x; s=np.where(m[te]>0,Z[te]@b,-1e9); return s
def loss(s,y): s=s-s.max(1,keepdims=True); return np.log(np.exp(s).sum(1))-(np.where(y>0,s,0)).sum(1)
def tree(M,X,y,m,tr,te):
    M.fit(X[tr][m[tr]>0],y[tr][m[tr]>0]); p=np.zeros(m[te].shape); p[m[te]>0]=M.predict_proba(X[te][m[te]>0])[:,1]; return np.where(m[te]>0,np.log(np.clip(p,.01,.99)),-1e9)
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(e[rng.integers(0,len(e),(8000,len(e)))].mean(1),[2.5,97.5]))
for T,mk in(('A: how agents move',feat.A),('B: which answer is right',feat.B)):
    X,y,m,q=mk(S); d=X.shape[1]; X=X.reshape(-1,K,d); y=y.reshape(-1,K); m=m.reshape(-1,K); fv=np.array([fo[z] for z in q]); E=np.zeros((len(q),K,len(TX))); pos=0
    if T[0]=='A':
        for w in S:
            for i in range(4):
                nx=w['h1'][i]; s=w['s'][i]
                if not nx: continue
                O=sorted(set(w['l0'])|{nx}|({s} if s else set()))
                if len(O)>K: continue
                for j,o in enumerate(O):
                    h=[z for z in range(4) if z!=i and w['l0'][z]==o]; E[pos,j]=np.mean([txt(w['q'],z) for z in h],0) if h else 0
                pos+=1
    else:
        for w in S:
            O=sorted(set(w['l0'])|{x for x in w['s'] if x})
            if len(O)>K or w['g'] not in O: continue
            for j,o in enumerate(O): h=[z for z in range(4) if w['l0'][z]==o]; E[pos,j]=np.mean([txt(w['q'],z) for z in h],0) if h else 0
            pos+=1
    assert pos==len(q); base=X[...,[2,4]] if T[0]=='A' else X[...,[0]]; hav=(np.abs(E).sum(2)>0)[...,None]*1.; C={'simple (firm count)' if T[0]=='A' else 'votes only':base,'all current inputs, linear':X,'all inputs + text inputs, linear':np.concatenate([X,hav,E],2)}; res={}
    for n,Z in C.items(): l=np.zeros(len(q)); ok=np.zeros(len(q)); 
    for n,Z in list(C.items())+[('all current inputs, boosted trees',X),('all current inputs, random forest',X),('inputs + text, random forest',C['all inputs + text inputs, linear'])]:
        l=np.zeros(len(q)); ok=np.zeros(len(q))
        for k in range(10):
            tr=fv!=k; te=fv==k; s=tree(GB(max_depth=3,max_iter=60,learning_rate=.06),Z,y,m,tr,te) if 'boosted' in n else tree(RF(300,min_samples_leaf=8,random_state=0,n_jobs=4),Z,y,m,tr,te) if 'forest' in n else cl(Z,y,m,tr,te); l[te]=loss(s,y[te]); t=s>=s.max(1,keepdims=True)-1e-9; ok[te]=(t*y[te]).sum(1)/t.sum(1)
        u,iv=np.unique(q,return_inverse=True); res[n]=(np.bincount(iv,l)/np.bincount(iv),ok)
    r0=next(iter(res.values()))[0]; print(f'\n{T}: {len(u)} questions, 10-fold'); [print(f'  {n:38s} error {a.mean():.3f}  gain over simplest {ci(r0-a)}  top pick right {o.mean():.3f}') for n,(a,o) in res.items()]
    if T[0]=='B': db=np.array([it[z]['debate'] for z in q]); print('  real debate on the same questions: right %.3f'%db.mean()); a=np.array([x for x in res['all inputs + text inputs, linear'][1]]); print('  inputs+text pick minus debate',ci(a-db))
