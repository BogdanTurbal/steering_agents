import json,collections,math
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
rng=np.random.default_rng(0); S='../recognition_qwen4_20261230/'
load=lambda p:{r['key']:r for r in map(json.loads,open(p))}
gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
R0=load(S+'records.jsonl'); all_=json.load(open(S+'ids.json')); L0={q:[R0[f'r0|{q}|a{i}']['parsed']['label'] for i in range(1,5)] for q in all_}
split=[q for q in all_ if len(set(L0[q]))>1]; una=[q for q in all_ if q not in split]; U=np.array([L0[q][0]==gold[q] for q in una],float)
def lead(v):
    c=collections.Counter(x for x in v if x).most_common(); return None if not c or(len(c)>1 and c[0][1]==c[1][1]) else c[0][0]
def credit(v,g):
    c=collections.Counter(x for x in v if x).most_common(); top=[l for l,n in c if n==c[0][1]] if c else []; return (g in top)/max(1,len(top))
rows={}
rows['round-0 vote (ties split)']={q:credit(L0[q],gold[q]) for q in split}
hist={}
for a in('debate','solo','labels'):
    D=load(a+'.jsonl'); H={}; F={}
    for q in split:
        try:
            H[q]=[L0[q]]+[[(D[f'{q}#t0|{t}|rev:{a}|a{i}']['parsed'] or {}).get('label') for i in range(1,5)] for t in range(2,7)]
        except KeyError: continue
        o=D.get(f'{q}#t0|6|orch:{a}|orchestrator'); l=lead(H[q][5]); F[q]=float((l or ((o or {}).get('parsed') or {}).get('label'))==gold[q])
    hist[a]=H; rows[a+' r5 (judge on ties)']=F
    print(a,'questions',len(H),'cost $%.3f'%sum(r['cost'] for r in D.values()),'vote by round (ties split), overall acc:',[round((U.sum()+sum(credit(H[q][t],gold[q]) for q in H))/(len(una)+len(H)),4) for t in range(6)],'final ties',sum(lead(H[q][5]) is None for q in H),'unanimous at r5',sum(len(set(H[q][5]))==1 for q in H))
J=load('judge.jsonl'); print('judge cost $%.3f'%sum(r['cost'] for r in J.values())); D=collections.defaultdict(list); Fr=collections.defaultdict(list)
for k,r in J.items():
    p=k.split('|')
    if r['parsed']:
        if p[0]=='duel': D[p[1]].append((p[2] if r['parsed']['label']=='A' else p[3],r['parsed']['label']))
        else: Fr[p[1]].append(r['parsed']['label'])
print('duel complete',sum(len(v)==8 for v in D.values()),'first pos %.3f'%np.mean([p=='A' for v in D.values() for _,p in v]),'gold in top2',sum(gold[q] in {x for x in L0[q]} for q in split),'in pair',sum(any(gold[q] in k.split('|')[2:4] for k in J if k.startswith(f'duel|{q}|')) for q in split))
rows['blind judge x8']={q:credit([x for x,_ in D[q]],gold[q]) for q in split if len(D[q])==8}
rows['blind judge x1 (mean)']={q:np.mean([x==gold[q] for x,_ in D[q]]) for q in split if D[q]}
rows['8 votes (4 + 4 fresh)']={q:credit(L0[q]+Fr[q],gold[q]) for q in split if len(Fr[q])==4}
rows['fresh 4 votes']={q:credit(Fr[q],gold[q]) for q in split if len(Fr[q])==4}
rows['r0 + duel votes pooled']={q:credit(L0[q]*2+[x for x,_ in D[q]],gold[q]) for q in split if len(D[q])==8}
base=rows['round-0 vote (ties split)']
def cmp(x,y):
    q=[k for k in split if k in x and k in y]; d=np.array([x[k]-y[k] for k in q]); s=len(una)/len(split)*len(q)+len(q); b=rng.choice(d,(10000,len(d))).sum(1)/s; return '%+.1f [%+.1f, %+.1f]'%(100*d.sum()/s,*(100*np.percentile(b,[2.5,97.5])))
print('unanimous right',U.sum(),'/',len(una)); print('%-28s %5s %6s %7s %-22s %s'%('method','n','split','overall','vs r0 vote','vs debate'))
for k,x in rows.items(): print('%-28s %5d %6.3f %7.4f %-22s %s'%(k,len(x),np.mean(list(x.values())),(U.sum()+sum(x.values())*len(split)/len(x))/400,cmp(x,base),cmp(x,rows['debate r5 (judge on ties)'])))
# accounting: rho, delta (ties at round 0 = headroom)
Hq=[q for q in split if gold[q] in L0[q] and lead(L0[q])!=gold[q]]; W=[q for q in split if lead(L0[q])==gold[q]]; un=[q for q in split if gold[q] not in L0[q]]
for k,x in rows.items():
    if k.startswith(('debate','solo','labels','blind judge x8','8 votes')):
        rh=np.mean([x[q] for q in Hq if q in x]); de=np.mean([1-x[q] for q in W if q in x]); io=np.mean([x[q] for q in un if q in x]); c=lambda v:norm.ppf(np.clip(v,.01,.99)); print(f'  {k:28s} rho {rh:.2f} (n={len(Hq)}) delta split leads {de:.2f} (n={len(W)}) iota {io:.3f} (n={len(un)}) dprime split {c(rh)-c(de):.2f}')
# R_k and keep/adopt
for a in hist:
    H=hist[a]; F=rows[a+' r5 (judge on ties)']; print(a,'R_k',{k:(round(np.mean(v),2),len(v)) for k in range(4) for v in [[F[q] for q in H if sum(x==gold[q] for x in L0[q])==k]] if v},'mean agent acc by round',[round(np.mean([x==gold[q] for q in H for x in H[q][t]]),3) for t in range(6)],'switch rate by round',[round(np.mean([u!=v for q in H for u,v in zip(H[q][t],H[q][t+1])]),3) for t in range(5)])
# choice model; pi from 4 fresh answers (independent of the debate)
def fitm(a,ts):
    X=[];y=[];Q=[]
    for q in hist[a]:
        if len(Fr[q])<4: continue
        for t in ts:
            for i in range(4):
                own=hist[a][q][t][i]; peers=[hist[a][q][t][j] for j in range(4) if j!=i]; nx=hist[a][q][t+1][i]
                if not nx: continue
                opts=sorted(set(Fr[q])|set(filter(None,hist[a][q][t]))|{gold[q],nx}); f=[]
                for o in opts:
                    m=peers.count(o); f.append([math.log((Fr[q].count(o)+.25)/(4+2.5)),o==own,m==1,m==2,m==3,o==gold[q]])
                X.append(np.array(f,float)); y.append(opts.index(nx)); Q.append(q)
    mx=max(len(x) for x in X); Z=np.zeros((len(X),mx,6)); M=np.full((len(X),mx),-1e9)
    for i,x in enumerate(X): Z[i,:len(x)]=x; M[i,:len(x)]=0
    y=np.array(y); Q=np.array(Q); uq,inv=np.unique(Q,return_inverse=True)
    def go(w,s=np.zeros(6)):
        def nll(b):
            u=Z@b+M; mu=u.max(1,keepdims=True); p=np.exp(u-mu); s_=p.sum(1); lp=u[np.arange(len(y)),y]-mu[:,0]-np.log(s_); g=Z[np.arange(len(y)),y]-(p[...,None]*Z).sum(1)/s_[:,None]; return -(w*lp).sum()+.01*(b@b),-(w[:,None]*g).sum(0)+.02*b
        return minimize(nll,s,jac=True,method='L-BFGS-B').x
    b=go(np.ones(len(y))); B=np.array([go(np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))[inv].astype(float),b) for _ in range(150)]); return b,np.percentile(B,[2.5,97.5],axis=0),len(y)
for a in('debate','labels'):
    for nm,ts in(('r0->1',[0]),('later',[1,2,3,4])):
        b,c,n=fitm(a,ts); print(a,nm,n,' '.join(f'{k} {v:.2f}[{lo:.2f},{hi:.2f}]' for k,v,lo,hi in zip(('theta','kappa','l1','l2','l3','tau'),b,*c)))
