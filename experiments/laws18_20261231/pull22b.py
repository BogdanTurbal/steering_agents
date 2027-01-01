"""How does the hidden pull act? Fit variants by marginal likelihood (Monte Carlo over pulls), 5 folds by question, then simulate and measure momentum.
u(o) = own*(k + s1*z_o) + c*peers + s0*z_o + b*firstvotes_o + tau*gold.  z ~ N(0,1) per question and answer; optional AR(1) over rounds with memory rho."""
import json,sys,collections,numpy as np,torch; torch.set_num_threads(3)
import contextlib,io
src=open('emerge_fixed.py').read().split("\nfor M in(")[0]; exec(src)
M=sys.argv[1]; NS=400; T=5
D=[w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]
MODE=sys.argv[2] if len(sys.argv)>2 else 'main'; SEED=int(sys.argv[3]) if len(sys.argv)>3 else 0
if MODE=='null': rng=np.random.default_rng(100+SEED); D=simulate(D,PR,1) if all('model' in w for w in D) else D; [w.update(model=M) for w in D]
qs=sorted({w['q'] for w in D}); K=max(len({x for h in w['H'] for x in h if x}) for w in D); opt={q:[] for q in qs}
for w in D: [opt[w['q']].append(x) for h in w['H'] for x in h if x and x not in opt[w['q']]]
K=max(map(len,opt.values())); n=len(D); own=np.zeros((n,T,4,K)); pe=own.copy(); held=own.copy(); y=np.zeros((n,T,4),int); ok=np.zeros((n,T,4)); f0=np.zeros((n,K)); gd=np.zeros((n,K)); qi=np.array([qs.index(w['q']) for w in D])
for d,w in enumerate(D):
    O=opt[w['q']]; H=w['H']; 
    for x in H[0]: f0[d,O.index(x)]+=1
    if G[w['q']] in O: gd[d,O.index(G[w['q']])]=1
    for t in range(min(T,len(H)-1)):
        a,b=H[t],H[t+1]
        if None in a or len(set(a))==1: continue
        for i in range(4):
            if b[i] is None or b[i] not in a: continue
            ok[d,t,i]=1; y[d,t,i]=O.index(b[i])
            for j in range(4): held[d,t,i,O.index(a[j])]=1; (own if i==j else pe)[d,t,i,O.index(a[j])]+=1
tt=lambda x:torch.tensor(x,dtype=torch.float64); own,pe,held,ok,f0,gd=map(tt,(own,pe,held,ok,f0,gd)); y=torch.tensor(y); g=torch.Generator().manual_seed(0); Z=torch.randn(len(qs),NS,T,K,dtype=torch.float64,generator=g)
# parameters: k1 c1 k2 c2 tau | s0 s0later s1 b rho(logit)
NM=['k1','c1','k2','c2','tau','s_direct','s_direct_later','s_own','b_first','rho']
V={'no pull':[],'direct pull (current)':[5],'through own reason':[7],'direct + own':[5,7],'direct, other strength later':[5,6],'direct + first votes':[5,8],'direct, redrawn with memory':[5,9],'own reason, redrawn with memory':[7,9],'memory + first votes':[5,8,9]}
if MODE=='null': V={k:V[k] for k in('direct pull (current)','direct, redrawn with memory')}
if MODE=='extra': V={'direct pull (current)':[5],'constant part + fresh part each round':[5,9],'memory + first votes':[5,8,9]}
FRESH=[False]
def full(p,ix):
    q=torch.zeros(10,dtype=torch.float64); idx=torch.tensor(list(range(5))+ix); q=q.index_put((idx,),p); rho=torch.sigmoid(q[9]) if 9 in ix else torch.tensor(1.,dtype=torch.float64); sl=q[6] if 6 in ix else q[5]; return q,rho,sl
def qll(p,ix,rows):
    q,rho,sl=full(p,ix); qq=torch.tensor(qi[rows]); z=[Z[:,:,0]]
    if 9 in ix:
        if FRESH[0]: z=[torch.sqrt(rho)*Z[:,:,0]+torch.sqrt(1-rho+1e-9)*torch.roll(Z[:,:,t],1,1) for t in range(T)]
        else:
            for t in range(1,T): z.append(rho*z[-1]+torch.sqrt(1-rho**2+1e-9)*Z[:,:,t])
    tot=torch.zeros(len(rows),NS,dtype=torch.float64)
    for t in range(T):
        zz=(z[t] if 9 in ix else z[0])[qq]; k,c,s=(q[0],q[1],q[5]) if t==0 else (q[2],q[3],sl)
        base=k*own[rows,t]+c*pe[rows,t]+q[4]*gd[rows][:,None]+q[8]*f0[rows][:,None]*(t>0); u=base[:,None]+s*zz[:,:,None]+q[7]*own[rows,t][:,None]*zz[:,:,None]; u=u.masked_fill(held[rows,t][:,None]==0,-1e9); lp=u-torch.logsumexp(u,-1,keepdim=True); l=lp.gather(-1,y[rows,t][:,None,:,None].expand(-1,NS,-1,1))[...,0]; tot=tot+(l*ok[rows,t][:,None]).sum(-1)
    uq,inv=torch.unique(qq,return_inverse=True); S=torch.zeros(len(uq),NS,dtype=torch.float64).index_add(0,inv,tot); return uq,torch.logsumexp(S,1)-np.log(NS)
st=[1.5,1.4,1.,1.,.6,.8,.8,.5,.1,1.]
def fitv(ix,rows):
    p=torch.tensor([st[j] for j in list(range(5))+ix],dtype=torch.float64,requires_grad=True); o=torch.optim.LBFGS([p],max_iter=30,line_search_fn='strong_wolfe')
    def cl(): o.zero_grad(); L=-qll(p,ix,rows)[1].sum()/len(rows)+.002*(p**2).sum(); L.backward(); return L
    o.step(cl); return p.detach()
def sim(p,ix,rep):
    q,rho,sl=full(p,ix); q=q.numpy(); rho=float(rho); sl=float(sl); out=[]; E={}
    for r in range(rep):
        for w in D:
            O=sorted(set(w['H'][0])); z=E.setdefault((w['q'],r),{})
            for o in O:
                if o not in z:
                    v=[rng.normal()]
                    if FRESH[0]: v=[np.sqrt(rho)*v[0]+np.sqrt(1-rho)*rng.normal() for _ in range(T)]
                    else: [v.append(rho*v[-1]+np.sqrt(max(0,1-rho**2))*rng.normal()) for _ in range(T-1)]
                    z[o]=v
            H=[[O.index(x) for x in w['H'][0]]]; fv=np.array([w['H'][0].count(o) for o in O]); gg=np.array([o==G[w['q']] for o in O])
            for t in range(T):
                a=np.array(H[-1]); zz=np.array([z[o][t] for o in O]); k,c,s=(q[0],q[1],q[5]) if t==0 else (q[2],q[3],sl); on=np.eye(len(O))[a]; u=np.where(on.sum(0)>0,k*on+c*(on.sum(0)-on)+q[4]*gg+s*zz+q[7]*on*zz+q[8]*fv*(t>0),-1e9); H.append((u+rng.gumbel(size=u.shape)).argmax(1).tolist() if len(set(H[-1]))>1 else list(H[-1]))
            out.append(dict(q=w['q'],H=[[O[i] for i in h] for h in H]))
    return out
fo=np.random.default_rng(1).permutation(len(qs))%5; nr=np.zeros(len(qs)); np.add.at(nr,qi,ok.sum((1,2)).numpy())
real=measure(D,60 if MODE=='main' else 5); print(f'{M}: {n} debates, {len(qs)} questions, {int(nr.sum())} answers\nREAL momentum %+.2f [%+.2f, %+.2f] | first votes %+.2f [%+.2f, %+.2f] | agree'%(*real['momentum'],*real['first-round votes']),np.round(real['agree'],2),'| change',np.round(real['change'],2),flush=True)
EE={}
for v,ix in V.items():
    FRESH[0]='fresh part' in v; e=np.zeros(len(qs))
    for h in range(5):
        p=fitv(ix,np.where(fo[qi]!=h)[0])
        with torch.no_grad(): uq,l=qll(p,ix,np.where(fo[qi]==h)[0]); e[uq.numpy()]=-l.numpy()
    EE[v]=e; p=fitv(ix,np.arange(n)); m=measure(sim(p,ix,8)); r0=EE.get('direct pull (current)',e); d=r0-e; J=np.random.default_rng(0).integers(0,len(qs),(3000,len(qs))); bb=d[J].sum(1)/nr[J].sum(1); q,rho,sl=full(p,ix)
    print(f"{v:33s} error {e.sum()/nr.sum():.4f} | better than current {d.sum()/nr.sum():+.4f} [{np.percentile(bb,2.5):+.4f}, {np.percentile(bb,97.5):+.4f}] | momentum {m['momentum'][0]:+.2f} first votes {m['first-round votes'][0]:+.2f} | agree {np.round(m['agree'],2)} change {np.round(m['change'],2)} | "+' '.join(f'{NM[j]}={float(x):.2f}' for j,x in zip(list(range(5))+ix,p))+(f' (memory {float(rho):.2f})' if 9 in ix else ''),flush=True)
