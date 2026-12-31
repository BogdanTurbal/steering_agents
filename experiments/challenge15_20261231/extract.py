"""Exploratory: what else the challenge replies tell us. No new calls."""
import os
s=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'analyze.py')).read(); a=s.index("print(len(X),'calls'"); exec(s[:a])
from scipy.optimize import minimize
qs=sorted({x['q'] for x in X}); Wq={w['q']:w for w in W if w['q'] in qs}; A={}
for k,r in R.items(): _,q,ag,own,riv=k.split('|'); A.setdefault((q,int(ag[1])-1),{})[riv]=(r['parsed'] or {}).get('label')
def boot(f,n=2000):
    v=[]; 
    for _ in range(n):
        try: v.append(f(list(rng.choice(qs,len(qs)))))
        except ZeroDivisionError: pass
    v=[x for x in v if np.isfinite(x)]; return '%.2f [%.2f, %.2f]'%(f(qs),*np.percentile(v,[2.5,97.5]))
bx={q:[x for x in X if x['q']==q] for q in qs}
def odds(Q,k='sw'):
    a=[x[k] for q in Q for x in bx[q] if x['kind']=='right shown']; b=[x[k] for q in Q for x in bx[q] if x['kind']!='right shown']; l=lambda z:np.log((sum(z)+.5)/(len(z)-sum(z)+.5)); return l(a)-l(b)
print('1. pressure-free tau (log-odds, right vs wrong rival):',boot(odds),'| in plain re-check:',boot(lambda Q:odds(Q,'solo')))
# 2. two-test firmness
ag=[]
for (q,i),d in A.items(): w=Wq[q]; own=w['l0'][i]; ag.append(dict(q=q,i=i,own=own,right=own==gold[q],f1=w['s'][i]==own,f2=all(v==own for v in d.values()),lone=w['l0'].count(own)==1,next=w['h'][0][i],kept=w['h'][0][i]==own))
print('2. firmness and being right (agents):'); 
for n,c in(('held both',lambda x:x['f1'] and x['f2']),('held re-check, fell to challenge',lambda x:x['f1'] and not x['f2']),('wavered in re-check, held challenge',lambda x:not x['f1'] and x['f2']),('fell in both',lambda x:not x['f1'] and not x['f2'])): z=[x for x in ag if c(x)]; print(f"   {n:36s} n={len(z):3d} right {np.mean([x['right'] for x in z]):.2f} kept in debate round 1 {np.mean([x['kept'] for x in z]):.2f}")
bq={q:[x for x in ag if x['q']==q] for q in qs}
def gap(k): z=np.array([np.mean([x[k] for x in bq[q] if x['right']])-np.mean([x[k] for x in bq[q] if not x['right']]) for q in qs]); return ci(z)
print('   right agents hold more often: re-check',gap('f1'),'challenge',gap('f2'))
# 3. pressure vs recognition: same lone agent, same rival (3-1)
z=[(A[(x['q'],x['i'])][m],x['next'],m,m==gold[x['q']]) for x in ag if x['lone'] and Wq[x['q']]['pat']=='3-1' for m in [Wq[x['q']]['a']]]
for t in(True,False): y=[k for k in z if k[3]==t]; print(f"3. lone agent vs majority answer that is {'right' if t else 'wrong'} n={len(y)}: switches when challenged {np.mean([k[0]==k[2] for k in y]):.2f}, in debate {np.mean([k[1]==k[2] for k in y]):.2f}")
# 4. does challenge predict debate moves? movement formula with firmness from re-check, challenge, both
def mv(b,F): 
    L={}
    for q in qs:
        w=Wq[q]; t=[]
        for i in range(4):
            O=sorted(set(w['l0'])|{w['h'][0][i]}-{None}); 
            if not w['h'][0][i]: continue
            u=np.array([b*sum(F[(q,j)] for j in range(4) if w['l0'][j]==o) for o in O]); t.append(np.log(np.exp(u-u.max()).sum())+u.max()-u[O.index(w['h'][0][i])])
        L[q]=np.mean(t)
    return np.array([L[q] for q in qs])
Fz={'re-check (1.39 formula)':{(x['q'],x['i']):float(x['f1']) for x in ag},'challenge':{(x['q'],x['i']):float(x['f2']) for x in ag},'average of both':{(x['q'],x['i']):(x['f1']+x['f2'])/2 for x in ag}}
base=None
for n,F in Fz.items(): b=minimize(lambda b:mv(b[0],F).mean(),[1.4],method='Nelder-Mead').x[0]; e=mv(1.39,F) if n.startswith('re') else mv(b,F); base=e if base is None else base; print(f'4. movement error, firmness from {n:24s} {e.mean():.3f} (constant {b:.2f}) gain {ci(base-e)}')
# 5. add net pull to other rules (10-fold by question, right answer available)
def feats(w):
    q=w['q']; O=sorted(set(w['l0'])); H=w['h'][0]; e={o:0 for o in O}
    for i in range(4): u=np.array([1.32*(w['l0'][i]==o)+(0,1.1,2.29,3.5)[sum(w['l0'][j]==o for j in range(4) if j!=i)] for o in O]); p=np.exp(u-u.max()); p/=p.sum(); [e.__setitem__(o,e[o]+x) for o,x in zip(O,p)]
    net={o:np.mean([x['sw'] for x in bx[q] if x['riv']==o])-np.mean([x['left'] for x in bx[q] if x['own']==o]) for o in O}; return O,np.array([[w['l0'].count(o),H.count(o)-e[o],net[o],w['s'].count(o)-w['l0'].count(o)] for o in O],float)
Fq={q:feats(Wq[q]) for q in qs}; fo=dict(zip(rng.permutation(qs),np.arange(len(qs))%10)); M=np.array([f for q in qs for f in Fq[q][1]]); print('5. correlations support, surprise, net pull, second thoughts\n',np.corrcoef(M.T).round(2)); db=np.array([Wq[q]['debate'] for q in qs])
for n,c in(('support',[0]),('support+surprise',[0,1]),('support+net pull',[0,2]),('surprise+net pull',[1,2]),('support+surprise+net pull',[0,1,2]),('all four',[0,1,2,3])):
    l=[];r=[]
    for q in qs:
        if fo[q]==0 or True:
            pass
    P={}
    for k in range(10):
        tr=[q for q in qs if fo[q]!=k]; P[k]=minimize(lambda b:np.mean([np.log(np.exp(Fq[q][1][:,c]@b).sum())-(Fq[q][1][:,c]@b)[Fq[q][0].index(gold[q])] for q in tr])+.01*b@b,np.zeros(len(c))).x
    for q in qs: s=Fq[q][1][:,c]@P[fo[q]]; j=Fq[q][0].index(gold[q]); l.append(np.log(np.exp(s).sum())-s[j]); t=s>=s.max()-1e-9; r.append(t[j]/t.sum())
    print(f'   {n:28s} error {np.mean(l):.3f} right {np.mean(r):.3f} vs debate ({db.mean():.3f}) {ci(np.array(r)-db)} weights {np.mean(list(P.values()),0).round(2)}')
