"""Baselines and a flexible ceiling for every part. Fitted on parts 0+1, scored on part 2."""
import sys,warnings,numpy as np; from common import *; from sklearn.ensemble import HistGradientBoostingClassifier as GB
warnings.filterwarnings('ignore')
for t in sys.argv[1:] or BASE:
    d=load(t); tr=np.where(d['part']<2)[0]; te=np.where(d['part']==2)[0]; q=d['q'][te]; R={}
    for n,(f,p0) in BASE[t].items(): p=fit(f,p0,d,tr); R[n]=(nll(f(p,d['X'][te].astype(float)),d,te),p)
    X=d['X']; g=GB(max_iter=120,learning_rate=.05,max_leaf_nodes=12,min_samples_leaf=60,l2_regularization=5,random_state=0)
    if X.ndim==2: g.fit(X[tr],d['y'][tr]); s=g.decision_function(X[te])
    else: m=d['m'][tr]>0; g.fit(X[tr][m],d['y'][tr][m]); s=np.log(np.clip(g.predict_proba(X[te].reshape(-1,X.shape[2]))[:,1],1e-4,1)).reshape(len(te),-1)
    R['flexible (boosted trees)']=(nll(s,d,te),[]); best=min((k for k in R if 'flex' not in k),key=lambda k:R[k][0].mean()); print(f'\n{t}: {len(te)} test rows, {len(set(q))} questions')
    for n,(e,p) in R.items(): print(f'  {n:32s} error {e.mean():.4f} | better than "{best}" by {boot(R[best][0]-e,q)} | {np.round(p,2).tolist()}')
    if len(set(d['tag'][te]))>1:
        for g_ in sorted(set(d['tag'][te])): i=d['tag'][te]==g_; print('     ',g_,int(i.sum()),{n[:18]:round(float(e[i].mean()),4) for n,(e,_) in R.items()})
