"""What is still missing? Pull model + popularity on 21 set-ups; add one agent-level term at a time. Fit on half of the questions, score on the other half. Memory-safe: chunks of questions, gradients accumulated."""
import sys,time; from pm import *; from runs import *; import pm
_,G=load('Qwen3.8'); sc=collections.defaultdict(collections.Counter)
for l in open(glob.glob(B+'sc20_vote_confirm200x2_2*')[0]+'/panel/decisions.jsonl'): r=json.loads(l); sc[r['id']].update(x for a,x in r['labels'].items() if x and a not in('a1','a2','a3','a4'))
pop=lambda q,o:float(np.log((sc[q][o]+.5)/(sum(sc[q].values())+5)))
def terms(w,t,i,o):
    H=w['H']; a=H[t]; own=a[i]==o; pe=sum(a[j]==o for j in range(len(a)) if j!=i); prev=H[t-1][i]==o if t else 0; held=0
    if own:
        for u in range(t-1,-1,-1):
            if H[u][i]==o: held+=1
            else: break
    c=[a.count(x) for x in set(a)]
    return [pe==2,pe==3,own*(pe==0),own*(pe>=1),own*(t>=2),pe*(t>=2),own*held,(H[0][i]==o)*(t>0),(prev and not own),a[0]==o and i!=0,a[-1]==o and i!=len(a)-1,a.count(o)-H[t-1].count(o) if t else 0,H[0].count(o)*(t>0),pop(w['q'],o)*own,own*(len(c)-2),(t>=2)*pop(w['q'],o),any(o in H[u] for u in range(t))*(t>0)]
TN=['2 peers, extra','3 peers, extra','own, alone','own, has company','own, round 3+','peers, round 3+','own x rounds held','own first answer','left it last round','agent 1 says so','last agent says so','gain last round','first votes','own x popularity','own x other options','popularity, round 3+','was proposed before']
class Big:
    def __init__(s,D,n=6,M=256,F=8):
        q=sorted({w['q'] for w in D}); s.p=[]
        for h in range(n):
            X=[w for w in D if w['q'] in set(q[h::n])]; d=Data(X,G); d.cov([pop]); d.draws(M,F,h); T=[]
            for w in X:
                H=w['H']
                for t in range(min(5,len(H)-1)):
                    a,b=H[t],H[t+1]
                    if None in a or len(set(a))==1: continue
                    L=sorted(set(a))
                    if not any(x in L for x in b): continue
                    T.append([[[float(z) for z in terms(w,t,i,L[j])] if j<len(L) else [0.]*len(TN) for j in range(d.A)] for i in range(d.A)])
            assert len(T)==d.n; d.T=torch.tensor(np.array(T),dtype=F32,device=dev); d.own0=d.own; s.p.append(d)
        s.na=sum(d.na.sum() for d in s.p)
def lossb(big,names,x,ix,grad):
    tot=0; per=[]
    for d in big.p:
        p={**P0,**dict(zip(names,x[:len(names)]))}; e=(d.T[...,ix]*torch.stack(list(x[len(names):]))).sum(-1) if ix else 0.
        d.own=d.own0; k1=torch.where(d.t==0,p['k1'],p['k2']); d.own=d.own0*k1[:,None,None]+e; l=-pm.loglik(d,{**p,'k1':1.,'k2':1.}); d.own=d.own0
        if grad: (l.sum()/float(big.na)).backward()
        tot+=float(l.sum()); per.append((l.detach().cpu().numpy(),d.na))
    return tot/float(big.na),per
N=['k1','c1','k2','c2','tau','sQ','sF','x0']
def fitb(big,ix,init,it=12):
    x=[torch.tensor(float(v),device=dev,requires_grad=True) for v in list(init)+[0.]*(len(N)+len(ix)-len(init))]; o=torch.optim.LBFGS(x,max_iter=it,line_search_fn='strong_wolfe')
    def cl(): o.zero_grad(); return torch.tensor(lossb(big,N,x,ix,True)[0])
    o.step(cl); return [float(v) for v in x]
if __name__=='__main__':
    D=[w for n in VAN+PROMPTS for w in run(n) if len(w['H'])==6]; qs=sorted({w['q'] for w in D}); h=dict(zip(qs,np.random.default_rng(3).permutation(len(qs))%2)); tr,te=Big([w for w in D if h[w['q']]==0]),Big([w for w in D if h[w['q']]==1]); t0=time.time(); b=fitb(tr,[],[1.3,1.3,.8,1.2,.6,1.2,.7,.6],20); print(len(D),'debates',int(tr.na),'+',int(te.na),'answers; base',dict(zip(N,np.round(b,2).tolist())),f'{time.time()-t0:.0f}s',flush=True)
    def ev(x,ix):
        with torch.no_grad(): _,p=lossb(te,N,[torch.tensor(v,device=dev) for v in x],ix,False); return np.concatenate([a for a,_ in p]),np.concatenate([n for _,n in p])
    e0,na=ev(b,[]); J=np.random.default_rng(0).integers(0,len(na),(2000,len(na))); res=[]; print('base error on unseen questions %.4f'%(e0.sum()/na.sum()))
    def rep(e,ref): d=ref-e; z=d[J].sum(1)/na[J].sum(1); return d.sum()/na.sum(),*np.percentile(z,[2.5,97.5])
    for i,n in enumerate(TN): x=fitb(tr,[i],b,8); r=rep(ev(x,[i])[0],e0); res.append((r[0],i)); print('  %-24s weight %+.2f | gain %+.4f [%+.4f, %+.4f]'%(n,x[-1],*r),flush=True)
    res.sort(reverse=True); print('best',[TN[i] for _,i in res[:4]],f'{time.time()-t0:.0f}s')
