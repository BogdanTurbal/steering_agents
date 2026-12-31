import json,collections,itertools,math,os
import numpy as np
from scipy.special import betaln,gammaln
from scipy.optimize import minimize
from scipy.stats import chi2,norm
rng=np.random.default_rng(0)
D={}
for l in open('records.jsonl'): r=json.loads(l); D[r['key']]=r
P=json.load(open('pairs.json')); ids=json.load(open('ids.json')); gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
L={q:[D[f'r0|{q}|a{i}']['parsed']['label'] for i in range(1,5)] for q in ids}; T={q:[D[f'r0|{q}|a{i}']['out'] for i in range(1,5)] for q in ids}
K=np.array([sum(x==gold[q] for x in L[q]) for q in ids]); N=len(ids)
ch=lambda n,k:gammaln(n+1)-gammaln(k+1)-gammaln(n-k+1)
pmf=lambda a,b,n:np.exp([ch(n,k)+betaln(a+k,b+n-k)-betaln(a,b) for k in range(n+1)])
def fit(k,n):
    c=np.bincount(k,minlength=n+1); f=lambda t:-(c*np.log(pmf(*np.exp(t),n)+1e-300)).sum()
    return np.exp(minimize(f,[-1.5,-1.5],method='Nelder-Mead').x)
a,b=fit(K,4); bs=np.array([fit(rng.choice(K,N),4) for _ in range(300)])
print('P1 Beta fit Qwen4 a=%.3f %s b=%.3f %s'%(a,np.percentile(bs[:,0],[2.5,97.5]).round(3),b,np.percentile(bs[:,1],[2.5,97.5]).round(3)))
obs=np.bincount(K,minlength=5)
for nm,p in(('own fit',pmf(a,b,4)),('PDF Beta(.15,.23)',pmf(.15,.23,4))):
    x=((obs-N*p)**2/(N*p)).sum(); df=2 if nm=='own fit' else 4; print('  k=0..4 observed',obs,nm,(N*p).round(1),'chi2 p=%.3f'%chi2.sf(x,df))
x4=np.array([math.comb(4,k)*(K.mean()/4)**k*(1-K.mean()/4)**(4-k) for k in range(5)]); print('  if equally hard',(N*x4).round(1))
# held out: fit on 3 agents, predict C4 (average over left-out agent)
R=np.array([[x==gold[q] for x in L[q]] for q in ids]); pr=[]
for j in range(4): aa,bb=fit(np.delete(R,j,1).sum(1),3); pr.append(1-pmf(aa,bb,4)[0])
print('  C4 predicted from 3 agents %.3f, measured %.3f'%(np.mean(pr),(K>0).mean()))
# P2
wp=[(u==v) for q in ids for u,v in itertools.combinations([x for x in L[q] if x!=gold[q]],2)]
perq=[np.mean([u==v for u,v in itertools.combinations(w,2)]) for q in ids for w in [[x for x in L[q] if x!=gold[q]]] if len(w)>1]
k2=[w[0]==w[1] for q in ids for w in [[x for x in L[q] if x!=gold[q]]] if len(w)==2]
cc=np.mean(k2); E=lambda i,j:np.exp(betaln(a+i,b+j)-betaln(a,b))
def lead(q): c=collections.Counter(L[q]).most_common(); return c[0][0] if len(c)==1 or c[0][1]>c[1][1] else None
V0=np.mean([lead(q)==gold[q] for q in ids]); H=(K>0).mean()-V0
print('P2 wrong pairs agree: all %.2f, when 2 right/2 wrong %.2f (n=%d) | headroom predicted %.3f measured %.3f; V0 %.3f C %.3f V0/H %.2f'%(np.mean(perq),cc,len(k2),4*E(1,3)+6*cc*E(2,2),H,V0,(K>0).mean(),V0/H))
# duel as detector: unanimous kept
s={}
for q in P: s[q]=np.mean([np.mean([(D[f'pair|{q}|{o}|{k}']['parsed']['label']==('A','B')[o]) for k in range(4)]) for o in(0,1)])
cred=lambda x:1.0 if x>.5 else .5 if x==.5 else 0.
h=[q for q in P if lead(q)!=gold[q]]; w=[q for q in P if lead(q)==gold[q]]; una4=int((K==4).sum())
def stat(h,w): rho=np.mean([cred(s[q]) for q in h]); dam=np.sum([1-cred(s[q]) for q in w]); return rho,dam/(len(w)+una4),dam/len(w)
rho,de,ds=stat(h,w); print('duel: headroom',len(h),'rho %.2f delta(all leads) %.3f delta(split leads) %.2f dprime all %.2f split-only %.2f'%(rho,de,ds,norm.ppf(rho)-norm.ppf(de),norm.ppf(rho)-norm.ppf(ds)))
bb=[]
for _ in range(2000):
    r=stat(rng.choice(h,len(h)),rng.choice(w,len(w))); bb.append(norm.ppf(np.clip(r[0],.01,.99))-norm.ppf(np.clip(r[2],.01,.99)))
print('  split-only dprime CI',np.percentile(bb,[2.5,97.5]).round(2))
# choice model for a blind judge: logit = theta*log(ng/nw)+tau (no peers, no own answer)
qs=list(P); x=np.array([math.log((P[q][2]+.5)/(P[q][3]+.5)) for q in qs]); y=np.array([s[q] for q in qs])
def lf(x,y): 
    f=lambda t:-(y*-np.logaddexp(0,-(t[0]*x+t[1]))+(1-y)*-np.logaddexp(0,t[0]*x+t[1])).sum(); return minimize(f,[.5,.5]).x
t=lf(x,y); B=[]
for _ in range(1000): i=rng.integers(0,len(x),len(x)); B.append(lf(x[i],y[i]))
print('judge theta %.2f %s tau %.2f %s'%(t[0],np.percentile(np.array(B)[:,0],[2.5,97.5]).round(2),t[1],np.percentile(np.array(B)[:,1],[2.5,97.5]).round(2)))
# direction 2: on split questions with gold, do right agents think less?
d=[]; win=[]
for q in P:
    r=[t for t,l in zip(T[q],L[q]) if l==gold[q]]; z=[t for t,l in zip(T[q],L[q]) if l!=gold[q]]
    d.append(np.mean([(u<v)+.5*(u==v) for u in r for v in z]))
m=np.array(d); bm=[rng.choice(m,len(m)).mean() for _ in range(5000)]; print('P(right agent used fewer tokens than wrong one, same question) %.3f %s'%(m.mean(),np.percentile(bm,[2.5,97.5]).round(3)))
