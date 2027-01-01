"""Everything Qwen3.8 ever said about 200 questions (42 debates + 32 separate answers each): how often can the right answer be found? Weights learned on other questions (10 folds)."""
import json,glob,collections,numpy as np; from runs import *; from scipy.optimize import minimize
G=json.load(open('../laws18_20261231/all.json'))['gold']; rng=np.random.default_rng(0); sc=collections.defaultdict(collections.Counter); fv=collections.defaultdict(collections.Counter); en=collections.defaultdict(collections.Counter); one=collections.defaultdict(list); pr=collections.defaultdict(collections.Counter)
for l in open(glob.glob(B+'sc20_vote_confirm200x2_2*')[0]+'/panel/decisions.jsonl'): r=json.loads(l); sc[r['id']].update(x for a,x in r['labels'].items() if x and a not in('a1','a2','a3','a4'))
for n in VAN+PROMPTS+[p+'_200x2' for p in('vanilla_blind_lab','vanilla_corridor_consults','vanilla_courtroom','vanilla_dissent_hearing','vanilla_evidence_board','vanilla_independent_audit','vanilla_mm_conference','vanilla_pairwise_tournament','vanilla_ranked_ballot','vanilla_sealed_appeals')]:
    last={}
    for l in open(sorted(glob.glob(B+n+'_2*'))[0]+'/panel/decisions.jsonl'):
        r=json.loads(l); L=[x for x in r['labels'].values() if x]
        if r['round']==0: fv[r['id']].update(L)
        elif r['run'] not in last or r['round']>last[r['run']][0]: last[r['run']]=(r['round'],r['id'],L,r['protocol'])
    for t,q,L,p in last.values():
        (en if p=='debate' else pr)[q].update({x:c/len(L) for x,c in collections.Counter(L).items()})
        if n in VAN: c=collections.Counter(L); m=max(c.values()); one[q].append((c[G[q]]==m)/sum(v==m for v in c.values()))
Q=sorted(sc); O='ABCDEFGHIJ'; f=lambda c,q,e=.5: np.array([np.log((c[q][o]+e)/(sum(c[q].values())+10*e)) for o in O]); X=np.array([np.stack([f(sc,q),f(fv,q),f(en,q),f(pr,q)],1) for q in Q]); y=np.array([O.index(G[q]) for q in Q]); fo=rng.permutation(len(Q))%10
def fit(X,y):
    def g(p): u=X@p; u=u-u.max(1,keepdims=True); e=np.exp(u); return -(u[np.arange(len(y)),y]-np.log(e.sum(1))).mean()+.003*p@p
    return minimize(g,np.zeros(X.shape[2]),method='BFGS').x
single=np.array([np.mean(one[q]) for q in Q]); V={'one plain debate':single}
for n,c in(('most common of 32 separate answers',0),('most common first answer, all set-ups',1),('winner over 42 debates',2),('winner over 20 runs of ten protocols',3)): V[n]=(X[...,c].argmax(1)==y).astype(float)
for n,c in(('all four, learned weights',[0,1,2,3]),):
    a=np.zeros(len(Q))
    for h in range(10): p=fit(X[fo!=h][...,c],y[fo!=h]); a[fo==h]=(X[fo==h][...,c]@p).argmax(1)==y[fo==h]
    V[n]=a; print('weights',fit(X[...,c],y).round(2))
split=np.array([max(sc[q].values())/sum(sc[q].values())<.8 for q in Q]); ci=lambda d:'%+.3f [%+.3f, %+.3f]'%(d.mean(),*np.percentile(d[rng.integers(0,len(d),(5000,len(d)))].mean(1),[2.5,97.5])); print(len(Q),'questions,',split.sum(),'uncertain (top answer under 80% of separate answers); debates per question',np.mean([sum(en[q].values()) for q in Q]))
for n,v in V.items(): print(f'  {n:40s} all {v.mean():.3f} | uncertain {v[split].mean():.3f} | against one debate {ci(v-single)}, uncertain {ci((v-single)[split])}')
print('right answer proposed at least once in any run: %.3f, in at least 5%% of first answers: %.3f'%(np.mean([fv[q][G[q]]>0 for q in Q]),np.mean([fv[q][G[q]]/sum(fv[q].values())>=.05 for q in Q])))
w=[q for q in Q if max(en[q],key=en[q].get)!=G[q]]; s=[en[q].most_common(1)[0][1]/sum(en[q].values()) for q in w]; print(f'wrong winners: {len(w)}; the wrong answer wins on average {np.mean(s):.2f} of the 42 debates; in {np.mean(np.array(s)>.9):.2f} of these questions it wins over 90%')
