"""Out-of-sample test: V6 choice-model coefficients (Qwen3.8) predict the Qwen4 debates from round 0."""
import io,contextlib
src=open('analyze.py').read().split("# choice model")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
V1=(.54,1.15,(0,1.59,2.60,3.37),.60); V2=(.31,.93,(0,2.80,3.90,6.17),.07); A='ABCDEFGHIJ'; NS=400
def sim(q,c1=V1,c2=V2,tau=True):
    g=A.index(gold[q]); pi=np.array([Fr[q].count(o) for o in A],float)+.25; lp=np.log(pi/pi.sum()); S=np.tile([A.index(x) for x in L0[q]],(NS,1)); acc=[]; sw=[]
    for t in range(5):
        th,ka,la,ta=c1 if t==0 else c2; la=np.array(la); cnt=(S[:,:,None]==np.arange(10)).sum(1); N=np.empty_like(S)
        for i in range(4):
            own=(S[:,i,None]==np.arange(10)); u=th*lp+ka*own+la[cnt-own]+(ta*(np.arange(10)==g) if tau else 0); N[:,i]=(u+rng.gumbel(size=u.shape)).argmax(1)
        sw.append((N!=S).mean()); S=N
    c=(S[:,:,None]==np.arange(10)).sum(1); top=c==c.max(1,keepdims=True); return (top[:,g]/top.sum(1)).mean(),(c.max(1)==4).mean(),sw
q4=[q for q in split if len(Fr[q])==4]; out={q:sim(q) for q in q4}; p={q:out[q][0] for q in q4}; nt={q:sim(q,tau=False)[0] for q in q4}
ov=lambda x:100*(U.sum()+sum(x.values())*len(split)/len(x))/400
print('overall accuracy: V6 predicts %.1f, without tau %.1f | debate %.1f labels %.1f | r0 vote %.1f'%(ov(p),ov(nt),ov(rows['debate r5 (judge on ties)']),ov(rows['labels r5 (judge on ties)']),ov(base)))
kk={q:sum(x==gold[q] for x in L0[q]) for q in q4}; d=rows['debate r5 (judge on ties)']; lb=rows['labels r5 (judge on ties)']
for k in range(4): s=[q for q in q4 if kk[q]==k]; print(f'k={k} n={len(s)} predicted {np.mean([p[q] for q in s]):.2f} debate {np.mean([d[q] for q in s]):.2f} labels {np.mean([lb[q] for q in s]):.2f} simple k/4 {k/4:.2f}')
print('unanimous at end predicted %.2f actual %.2f'%(np.mean([out[q][1] for q in q4]),np.mean([len(set(hist["debate"][q][5]))==1 for q in q4])),'| switch rate predicted',np.mean([out[q][2] for q in q4],0).round(3),'actual',[round(np.mean([u!=v for q in q4 for u,v in zip(hist['debate'][q][t],hist['debate'][q][t+1])]),3) for t in range(5)])
Rk=[.01,.21,.65,.95]; H=[q for q in q4 if kk[q]>0]
def sc(f,y,s): e=np.array([(f(q)-y[q])**2 for q in s]); return e
def show(nm,f): print('  Brier (questions with a right answer proposed) %-34s debate %.3f labels %.3f'%(nm,sc(f,d,H).mean(),sc(f,lb,H).mean()))
show('full V6 model',lambda q:p[q]); show('V6 table by k only',lambda q:Rk[kk[q]]); show('round-0 vote stands',lambda q:base[q]); show('k/4 (pure copying)',lambda q:kk[q]/4); show('constant',lambda q:np.mean([d[x] for x in H]))
e=sc(lambda q:Rk[kk[q]],d,H)-sc(lambda q:p[q],d,H); print('  full model better than k table by %.3f [%.3f, %.3f]'%(e.mean(),*np.percentile(rng.choice(e,(10000,len(e))).mean(1),[2.5,97.5])))
# same outcome in debate and labels-only: noise ceiling
print('debate and labels end the same way on',round(np.mean([d[q]==lb[q] for q in H]),2),'of',len(H))
