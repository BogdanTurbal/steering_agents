"""Step 1: can one hidden confidence replace kappa/firmness/theta and explain tau? 155 old split questions, no new calls.
confidence signals: h = share of 5 solo re-check rounds in which the agent still gave its round-0 answer; pi = share of 4 fresh solo answers."""
import io,contextlib
src=open('model_v2.py').read().split("base_=[0,1,2,3,4]")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
S_=hist['solo']; h={q:[np.mean([S_[q][t][i]==L0[q][i] for t in range(1,6)]) for i in range(4)] for q in q4}
N=['stay','p1','p2','p3','held1','moved','theta','tau','npeers','stay*h','peers*h','soloshare']; ix=N.index
def rowsC(a,lab=None):
    X=[];y=[];Q=[]
    for q in q4:
        for i in range(4):
            own=L0[q][i]; P=[j for j in range(4) if j!=i]; nx=hist[a][q][1][i]; s=S_[q][1][i]
            if not nx: continue
            o_=sorted(set(Fr[q])|set(L0[q])|{gold[q],nx}|({s} if s else set()))
            X.append(np.array([[o==own,*(sum(L0[q][j]==o for j in P)==m for m in(1,2,3)),(o==own)*(s==own),(o==s)*(s!=own),math.log((Fr[q].count(o)+.25)/6.5),o==gold[q],sum(L0[q][j]==o for j in P),(o==own)*h[q][i],sum(h[q][j] for j in P if L0[q][j]==o),np.mean([S_[q][t][i]==o for t in range(1,6)])] for o in o_],float)); y.append(o_.index(nx)); Q.append(q)
    mx=max(map(len,X)); Z=np.zeros((len(X),mx,len(N))); M=np.full((len(X),mx),-1e9)
    for r,x in enumerate(X): Z[r,:len(x)]=x; M[r,:len(x)]=0
    return Z,M,np.array(y),np.array(Q)
MODELS={'V6 (equal stubbornness)':['stay','p1','p2','p3','theta'],'current (one yes/no re-check)':['stay','p1','p2','p3','held1','moved','theta'],'graded own confidence':['stay','p1','p2','p3','soloshare','theta'],'simple confidence sum':['stay*h','peers*h','theta'],'simple + head count':['stay*h','peers*h','npeers','theta'],'own share + head count':['soloshare','npeers','theta']}
for a in('debate','labels'):
    Z,M,y,Q=rowsC(a); fo=np.array([fold[q] for q in Q]); uq,inv=np.unique(Q,return_inverse=True); W_=[np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float) for _ in range(150)]; ref=None; print(f'== {a}: {len(y)} round-1 choices; CV log-loss without tau; tau when added')
    for nm,c in MODELS.items():
        c=[ix(k) for k in c]; l=np.zeros(len(y))
        for f in range(10): b=fitc(Z[fo!=f][:,:,c],M[fo!=f],y[fo!=f]); l[fo==f]=-ll(b,Z[fo==f][:,:,c],M[fo==f],y[fo==f])[0]
        s=np.bincount(inv,l); ref=s if ref is None else ref; e=ref-s; k=np.percentile([e[rng.integers(0,len(e),len(e))].sum()/len(y) for _ in range(4000)],[2.5,97.5]); c2=c+[ix('tau')]; b=fitc(Z[:,:,c2],M,y); B=[fitc(Z[:,:,c2],M,y,w)[-1] for w in W_]
        print(f'  {nm:32s} {l.mean():.3f} gain {e.sum()/len(y):+.3f} [{k[0]:+.3f}, {k[1]:+.3f}] | tau {b[-1]:.2f} [{np.percentile(B,2.5):.2f}, {np.percentile(B,97.5):.2f}] | coef {dict(zip([N[i] for i in c],fitc(Z[:,:,c],M,y).round(2).tolist()))}')
# does confidence track being right? same question
z=np.array([np.mean([h[q][i] for i in range(4) if L0[q][i]==gold[q]])-np.mean([h[q][i] for i in range(4) if L0[q][i]!=gold[q]]) for q in q4 if gold[q] in L0[q]]); print('graded confidence, right minus wrong agents: %+.3f [%+.3f, %+.3f] n=%d'%(z.mean(),*np.percentile(rng.choice(z,(10000,len(z))).mean(1),[2.5,97.5]),len(z)))
# weighted votes
def rule(f):
    r={}
    for q in q4:
        c={o:f(q,o) for o in set(L0[q])}; m=max(c.values()); t=[o for o in c if c[o]>m-1e-9]; r[q]=(gold[q] in t)/len(t)
    return r
dbt=rows['debate r5 (judge on ties)']; V={'plain vote':lambda q,o:L0[q].count(o),'vote weighted by graded confidence':lambda q,o:sum(h[q][i] for i in range(4) if L0[q][i]==o),'all solo answers pooled (r0 + 5 re-checks)':lambda q,o:L0[q].count(o)+sum(S_[q][t].count(o) for t in range(1,6)),'last solo re-check vote':lambda q,o:S_[q][5].count(o)}
print('all-400 accuracy; debate %.2f%%'%(100*(U.sum()+sum(dbt[q] for q in q4)*155/len(q4))/400))
for k,f in V.items(): x=rule(f); print('  %-44s %.2f%% vs vote %s vs debate %s'%(k,100*(U.sum()+sum(x.values())*155/len(x))/400,cmp(x,base),cmp(x,dbt)))
# learned weights: P(option right) among proposed, CV
X=[];y=[];qs=[]
for q in q4:
    if gold[q] not in L0[q]: continue
    o_=sorted(set(L0[q])); X.append([[L0[q].count(o),sum(h[q][i] for i in range(4) if L0[q][i]==o),math.log((Fr[q].count(o)+.25)/6.5)] for o in o_]); y.append(o_.index(gold[q])); qs.append(q)
for nm,c in(('votes',[0]),('votes+confidence',[0,1]),('votes+confidence+fresh',[0,1,2])):
    Z=np.zeros((len(X),4,len(c))); M=np.full((len(X),4),-1e9)
    for r,x in enumerate(X): Z[r,:len(x)]=np.array(x)[:,c]; M[r,:len(x)]=0
    fo=np.array([fold[q] for q in qs]); Y=np.array(y); ok=np.zeros(len(Y)); L=np.zeros(len(Y))
    for f in range(10):
        b=fitc(Z[fo!=f],M[fo!=f],Y[fo!=f]); l,p=ll(b,Z[fo==f],M[fo==f],Y[fo==f]); L[fo==f]=-l; g=p[np.arange(len(l)),Y[fo==f]]; ok[fo==f]=(g>=p.max(1)-1e-9)/(p>=p.max(1,keepdims=True)-1e-9).sum(1)
    print('  learned %-24s picks right %.3f of %d, log-loss %.3f, weights %s | debate on same %.3f'%(nm,ok.mean(),len(Y),L.mean(),fitc(Z,M,Y).round(2),np.mean([dbt[q] for q in qs])))
