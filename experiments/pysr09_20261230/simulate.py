"""Run round-1 formulas through 5 rounds and compare with how debates really ended. The firmness update rule is chosen on OLD splits, then scored on the fresh 3-1 splits."""
import os,io,contextlib
os.chdir('../confirm31_20261230'); __file__=os.path.abspath('flip.py'); src=open('flip.py').read().split("print('=====')")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
OLD=[dict(q=q,l0=L0[q],s=solo[q][1],h=hist['debate'][q][1:],debate=rows['debate r5 (judge on ties)'][q]) for q in q4]; o31=[w for w in OLD if sorted(collections.Counter(w['l0']).values())==[1,3]]
for w in OLD+W: c=collections.Counter(w['l0']).most_common(); w['a']=c[0][0]
NS=4000
def fitv6(ts):   # stay + 1,2,3 peers on old debates
    X=[];y=[]
    for w in OLD:
        for t in ts:
            cur=w['l0'] if t==0 else w['h'][t-1]
            for i in range(4):
                nx=w['h'][t][i]
                if not nx or None in cur: continue
                o_=sorted(set(w['l0'])|set(cur)|{nx}); X.append([[o==cur[i],*(sum(cur[j]==o for j in range(4) if j!=i)==m for m in(1,2,3))] for o in o_]); y.append(o_.index(nx))
    mx=max(map(len,X)); Z=np.zeros((len(X),mx,4)); M=np.full((len(X),mx),-1e9)
    for r,x in enumerate(X): Z[r,:len(x)]=x; M[r,:len(x)]=0
    return fitc(Z,M,np.array(y))
b1,b2=fitv6([0]),fitv6([1,2,3,4]); print('V6-style coefficients round 1',b1.round(2),'rounds 2-5',b2.round(2))
def sim(w,mode):
    O=sorted(set(w['l0'])); k=len(O); idx=np.array([O.index(x) for x in w['l0']]); S=np.tile(idx,(NS,1)); F=np.tile([w['s'][i]==w['l0'][i] for i in range(4)],(NS,1)).astype(float); F0=F.copy(); sw=[]
    for t in range(5):
        H1=S[:,:,None]==np.arange(k)
        if mode=='v6': b=b1 if t==0 else b2; n=H1.sum(1)[:,None,:]-H1; u=b[0]*H1+np.concatenate([[0],b[1:]])[n]
        else: u=np.repeat(1.39*(H1*F[:,:,None]).sum(1)[:,None,:],4,1)
        N=(u+rng.gumbel(size=u.shape)).argmax(2); ch=N!=S; sw.append(ch.mean())
        if mode=='switchers firm': F=np.where(ch,1,F)
        elif mode=='everyone firm after round 1': F=np.ones_like(F)
        elif mode=='switchers waver': F=np.where(ch,0,F)
        elif mode=='firm only for first answer': F=F0*(N==idx)
        S=N
    c=(S[:,:,None]==np.arange(k)).sum(1); top=c==c.max(1,keepdims=True); p=(top/top.sum(1,keepdims=True)).mean(0); return dict(zip(O,p)),(c.max(1)==4).mean(),sw
def score(S_,mode):
    R=[sim(w,mode) for w in S_]; pa=np.array([r[0].get(w['a'],0) for r,w in zip(R,S_)]); y=np.array([lead(w['h'][4])==w['a'] for w in S_],float); acc=np.mean([r[0].get(gold[w['q']],0) for r,w in zip(R,S_)])
    auc=np.mean([(u>v)+.5*(u==v) for u in pa[y==1] for v in pa[y==0]]); return pa,y,auc,acc,np.mean([r[1] for r in R]),np.mean([r[2] for r in R],0)
def real(S_): return np.mean([lead(w['h'][4])==w['a'] for w in S_]),np.mean([w['debate'] for w in S_]),np.mean([len(set(w['h'][4]))==1 for w in S_]),[np.mean([u!=v for w in S_ for u,v in zip(w['l0'] if t==0 else w['h'][t-1],w['h'][t])]) for t in range(5)]
def out(nm,S_,mode,ref=None):
    pa,y,auc,acc,un,sw=score(S_,mode); e=(pa-y)**2; print(f'  {mode:30s} majority wins {pa.mean():.3f} | sq err {e.mean():.4f} | AUC {auc:.2f} | right {acc:.3f} | unanimous {un:.2f} | switching '+' '.join(f'{x:.2f}' for x in sw)); return e
MODES=['switchers firm','everyone firm after round 1','switchers waver','firm only for first answer']; best=None
for nm,S_ in(('OLD 3-1 (choose rule here)',o31),('FRESH 3-1 (test)',W)):
    r=real(S_); v=np.mean([w['a']==gold[w['q']] for w in S_]); print(nm,len(S_),'REAL: majority wins %.3f | right %.3f (plain vote %.3f) | unanimous %.2f | switching %s'%(r[0],r[1],v,r[2],' '.join('%.2f'%x for x in r[3])))
    E={m:out(nm,S_,m) for m in MODES+['v6']}; y=np.array([lead(w['h'][4])==w['a'] for w in S_],float); p0=np.mean([lead(w['h'][4])==w['a'] for w in o31]); E['const']=(p0-y)**2; print('  constant from old data            sq err %.4f'%E['const'].mean())
    if best is None: best=min(MODES,key=lambda m:E[m].mean()); print('  -> chosen:',best)
print('fresh gain of chosen rule over V6-style',ci(E['v6']-E[best]),'| over constant',ci(E['const']-E[best]))
g_=np.array([sim(w,best)[0].get(gold[w['q']],0) for w in W])-np.array([w['vote'] for w in W],float); print('debate gain over vote on fresh: formula predicts',ci(g_),'| real',ci(np.array([w['debate']-w['vote'] if not isinstance(w['debate'],(bool,np.bool_)) else float(w['debate'])-float(w['vote']) for w in W])))
