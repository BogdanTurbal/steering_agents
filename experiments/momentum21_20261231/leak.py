"""Who carries momentum? Split supporters of each answer into just switched / stayed, and by what their reason says (admits a change, claims peer support). Next answer ~ softmax. Bootstrap by question."""
import json,re,collections,numpy as np; from scipy.optimize import minimize
rng=np.random.default_rng(0); ST=[s for s in json.load(open('states.json')) if s['t']]
SW=re.compile(r"\b(my|the) (prior|previous|earlier|initial|original|first|former)\b[^.;]{0,60}\b(wrong|incorrect|revers|overlook|conflict|mistak|error|fail|miss|misread|ignored|underestimat|flaw|not )|correct(ing|ed)? my|i (now )?(revise|switch|change|update|concede|defer|side|agree with peer)|revis(e|ing|ed) (to|my)|switch(ing|ed)? (to|my)|chang(e|ing|ed) (to|my)|reconsider|(prior|previous|earlier) answer|(prior|previous|earlier) choice",re.I)
PS=re.compile(r"(two|three|2|3|all|both|most|majority)( of (three|3|my|the))?( other)? peers? |peers? (\d (and|&) \d |\d/\d |\d, ?\d[^.;]{0,8} )?(agree|concur|support|favor|correctly|converge)|consensus|majority",re.I)
print('share of reasons:'); 
for M in('Qwen4','Qwen3.8'):
    for nm,w in(('switched',True),('kept',False)): z=[r for s in ST if s['M']==M for a,b,r in zip(s['now'],s['prev'],s['rat']) if (a!=b)==w]; print(f'  {M} agents who {nm:8s} n={len(z):4d}: admit a change {np.mean([bool(SW.search(r)) for r in z]):.2f}, cite peer support {np.mean([bool(PS.search(r)) for r in z]):.2f}, words {np.mean([len(r.split()) for r in z]):.0f}')
NM=['own','peers','gain','own, just switched','peers just switched','own admits change','peers admit change','peers cite support','own cites support']
def build(S,ans=lambda s:s['next']):
    X=[];M=[];Y=[];Q=[]
    for s in S:
        O=sorted(set(s['now'])); c=collections.Counter(s['now']); p=collections.Counter(s['prev']); new=[a!=b for a,b in zip(s['now'],s['prev'])]; sw=[bool(SW.search(r)) for r in s['rat']]; ps=[bool(PS.search(r)) for r in s['rat']]; an=ans(s)
        for i in range(4):
            if an[i] not in O: continue
            x=np.zeros((4,9)); m=np.zeros(4)
            for j,o in enumerate(O): own=s['now'][i]==o; P=[k for k in range(4) if k!=i and s['now'][k]==o]; x[j]=[own,len(P),c[o]-p[o],own*new[i],sum(new[k] for k in P),own*sw[i],sum(sw[k] for k in P),sum(ps[k] for k in P),own*ps[i]]; m[j]=1
            X.append(x);M.append(m);Y.append(O.index(an[i]));Q.append(s['q'])
    return np.array(X),np.array(M),np.array(Y),np.array(Q)
def nl(p,X,M,Y): u=np.where(M>0,X@p,-1e9); u=u-u.max(1,keepdims=True); return -(u[np.arange(len(Y)),Y]-np.log(np.exp(u).sum(1)))
def fit(X,M,Y,l=.003):
    def f(p): u=np.where(M>0,X@p,-1e9); u=u-u.max(1,keepdims=True); e=np.exp(u); s=e.sum(1); P=e/s[:,None]; r=np.arange(len(Y)); return -(u[r,Y]-np.log(s)).mean()+l*p@p,-(X[r,Y]-(P[...,None]*X).sum(1)).mean(0)+2*l*p
    return minimize(f,np.zeros(X.shape[2]),jac=True,method='BFGS').x
MO={'votes':[0,1],'votes + gain':[0,1,2],'votes + who just switched':[0,1,3,4],'votes + gain + who just switched':[0,1,2,3,4],'votes + admits change':[0,1,5,6],'votes + switched + admits':[0,1,3,4,5,6],'votes + all':[0,1,2,3,4,5,6,7,8]}
def report(t,D,mods=MO,nb=200):
    X,M,Y,Q=D; u=np.unique(Q); ro={q:np.where(Q==q)[0] for q in u}; fo=dict(zip(u,rng.permutation(len(u))%10)); f=np.array([fo[q] for q in Q]); bs=[np.concatenate([ro[q] for q in rng.choice(u,len(u))]) for _ in range(nb)]; print(f'\n{t}: {len(Y)} answers, {len(u)} questions'); E={}
    for k,c in mods.items():
        e=np.zeros(len(Y)); 
        for h in range(10):
            if (f==h).any(): e[f==h]=nl(fit(X[f!=h][...,c],M[f!=h],Y[f!=h]),X[f==h][...,c],M[f==h],Y[f==h])
        E[k]=e; p=fit(X[...,c],M,Y); B=np.array([fit(X[i][...,c],M[i],Y[i]) for i in bs]); d=E['votes']-e; dd=np.array([d[i].mean() for i in bs]); print(f'  {k:34s} error {e.mean():.4f} (gain over votes {d.mean():+.4f} [{np.percentile(dd,2.5):+.4f}, {np.percentile(dd,97.5):+.4f}]) '+' | '.join('%s %+.2f [%+.2f, %+.2f]'%(NM[j],p[z],*np.percentile(B[:,z],[2.5,97.5])) for z,j in enumerate(c)))
if __name__=='__main__':
    for M in('Qwen4','Qwen3.8'): report(M+' saved debates, later rounds',build([s for s in ST if s['M']==M]))
    R={}
    for l in open('records.jsonl'): r=json.loads(l); R[r['key']]=(r['parsed'] or {}).get('label')
    C=json.load(open('cases.json')); K={(s['q'],s['t']):s for s in ST if s['M']=='Qwen4'}; S=[K[(c['q'],c['t'])] for c in C]; sm={k:MO[k] for k in('votes','votes + who just switched','votes + admits change')}
    for v in 'AB': report(f'new answers, version {v}',build(S,lambda s:[R[f"{s['q']}|{s['t']}|{v}|a{i}"] for i in range(1,5)]),sm)
