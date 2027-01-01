"""Does a small MLP that reads the reasoning choose better than votes alone? 10-fold cross-validation by question; all fitting inside training folds.
python train.py [shuffle]   shuffle = control: texts are swapped between questions, so any gain must vanish"""
import json,os,sys,collections,numpy as np,torch
from concurrent.futures import ProcessPoolExecutor
os.chdir(os.path.dirname(os.path.abspath(__file__))); D=json.load(open('data.json')); S,ALL=D['S'],D['ALL']; X=np.load('emb.npz')['X'].astype(np.float32); K=8; SH='shuffle' in sys.argv
P=32; SEEDS=5
def expect(l0,O):
    e=np.zeros(len(O))
    for i in range(4): u=np.array([1.32*(l0[i]==o)+(0,1.1,2.29,3.5)[sum(l0[j]==o for j in range(4) if j!=i)] for o in O]); p=np.exp(u-u.max()); e+=p/p.sum()
    return e
if SH:
    r=np.random.default_rng(1); pm=r.permutation(len(S)); E0=[S[i]['e0'] for i in pm]; E1=[S[i]['e1'] for i in pm]
    for w,a,b in zip(S,E0,E1): w['e0'],w['e1']=a,b
n=len(S); V=np.zeros((n,K,3)); A0=np.zeros((n,4,K)); A1=np.zeros((n,4,K)); M=np.zeros((n,K)); Y=np.zeros((n,K))
C0=np.zeros((n,4,X.shape[1]),np.float32); C1=C0.copy()
for a,w in enumerate(S):
    O=sorted(set(w['l0'])|{x for x in w['h1'] if x}); assert len(O)<=K; w['O']=O; ex=expect(w['l0'],O)
    for j,o in enumerate(O): c0,c1=w['l0'].count(o),w['h1'].count(o); V[a,j]=c0,c1,c1-ex[j]; M[a,j]=1; Y[a,j]=o==w['g']
    for i in range(4):
        A0[a,i,O.index(w['l0'][i])]=1
        if w['h1'][i]: A1[a,i,O.index(w['h1'][i])]=1
    C0[a]=X[w['e0']]-X[w['e0']].mean(0); C1[a]=X[w['e1']]-X[w['e1']].mean(0)
qs=np.array([w['q'] for w in S]); fold=np.random.default_rng(0).permutation(n)%10; has=Y.sum(1)>0
aq=np.array([w['q'] for w in ALL]); aX=np.stack([X[w['e0']] for w in ALL]); aY=np.array([[l==w['g'] for l in w['l0']] for w in ALL],np.float32)
def credit(s,y,m): s=np.where(m>0,s,-1e9); t=s>=s.max(1,keepdims=True)-1e-6; return (t*y).sum(1)/t.sum(1)
class Net(torch.nn.Module):
    def __init__(s,d,kind):
        super().__init__(); s.kind=kind; s.v=torch.nn.Linear(3,1,bias=False); torch.nn.init.zeros_(s.v.weight)
        mk=lambda:torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(d,12),torch.nn.Tanh(),torch.nn.Dropout(.2),torch.nn.Linear(12,1)) if kind=='mlp' else torch.nn.Linear(d,1,bias=False)
        if kind!='votes': s.f0,s.f1=mk(),mk()
    def forward(s,V,F0,F1,A0,A1,M):
        z=s.v(V)[...,0]
        if s.kind!='votes': z=z+(s.f0(F0)*A0).sum(1)+(s.f1(F1)*A1).sum(1)
        return z.masked_fill(M==0,-1e9)
def fit(kind,wd,tr,te,V,F0,F1,seeds=SEEDS):
    T=lambda x,i:torch.tensor(x[i],dtype=torch.float32); t=[T(x,tr) for x in(V,F0,F1,A0,A1,M)]; e=[T(x,te) for x in(V,F0,F1,A0,A1,M)]; y=T(Y,tr); out=0
    for sd in range(1 if kind!='mlp' else seeds):
        torch.manual_seed(sd); N=Net(F0.shape[2],kind); txt=[p for k,p in N.named_parameters() if not k.startswith('v.')]; g=[{'params':N.v.parameters(),'weight_decay':.02}]+([{'params':txt,'weight_decay':wd}] if txt else []); o=torch.optim.AdamW(g,lr=.02)
        # penalties are added to the loss (true L2), AdamW decay off
        for q in o.param_groups: q['l2']=q['weight_decay']; q['weight_decay']=0
        for _ in range(250):
            N.train(); o.zero_grad(); L=-(torch.log_softmax(N(*t),1).masked_fill(t[5]==0,0)*y).sum(1).mean()+sum(q['l2']*(p**2).sum() for q in o.param_groups for p in q['params']); L.backward(); o.step()
        N.eval()
        with torch.no_grad(): out=out+torch.log_softmax(N(*e),1).numpy()
    return out
def nll(s,y,m): return -(np.where(y>0,s,0)).sum(1)
def one(k):
    torch.set_num_threads(1); te=np.where(fold==k)[0]; tr=np.where((fold!=k)&has)[0]
    def red(trn):   # PCA and scale, training rows only
        out=[]
        for C in(C0,C1): Z=C[trn].reshape(-1,C.shape[2]); u,s,vt=np.linalg.svd(Z-Z.mean(0),full_matrices=False); W=vt[:P]; F=C@W.T; out.append(F/(F[trn].reshape(-1,P).std(0)+1e-9))
        return out
    inner=np.random.default_rng(k).permutation(len(tr))%4; R={}
    F0,F1=red(tr); R['votes']=fit('votes',0,tr,te,V,F0,F1)
    for kind,grid in(('linear',(.01,.05,.2,1.)),('mlp',(.002,.01,.05,.2))):
        sc=[]
        for wd in grid:
            z=0
            for j in range(4): a,b=tr[inner!=j],tr[inner==j]; G0,G1=red(a); s=fit(kind,wd,a,b,V,G0,G1,seeds=2); s=s/(2 if kind=='mlp' else 1); z+=nll(s,Y[b],M[b]).sum()
            sc.append(z)
        R[kind]=fit(kind,grid[int(np.argmin(sc))],tr,te,V,F0,F1); R[kind+'_wd']=grid[int(np.argmin(sc))]
    # second version: trust trained on every first answer outside the test fold, raw text vectors
    if not SH:
        tq=set(qs[te]); inn=np.array([q not in tq for q in aq]); Zt=aX[inn].reshape(-1,aX.shape[2]); yt=aY[inn].reshape(-1); mu=Zt.mean(0); c=np.linalg.eigh(np.cov((Zt-mu).T))[1][:,::-1][:,:64]; sd=((Zt-mu)@c).std(0)
        pj=lambda Z:torch.tensor((Z-mu)@c/sd,dtype=torch.float32); a,b=pj(Zt),torch.tensor(yt); qi=np.repeat(np.arange(inn.sum()),4); tot=0; H=0; oof=np.zeros(len(yt)); f5=np.random.default_rng(7).permutation(inn.sum())%5
        def tr1(a,b,seed):
            torch.manual_seed(seed); m=torch.nn.Sequential(torch.nn.Dropout(.2),torch.nn.Linear(64,32),torch.nn.Tanh(),torch.nn.Dropout(.2),torch.nn.Linear(32,1)); o=torch.optim.AdamW(m.parameters(),lr=.005,weight_decay=.1)
            for ep in range(150): m.train(); o.zero_grad(); torch.nn.functional.binary_cross_entropy_with_logits(m(a)[:,0],b).backward(); o.step()
            return m.eval()
        for j in range(5):
            u=f5[qi]!=j; m=tr1(a[u],b[u],j)
            with torch.no_grad(): oof[~u]=m(a[~u])[:,0].numpy()
        ms=[tr1(a,b,s) for s in range(3)]; tv=dict(zip([q for q,i in zip(aq,inn) if i],oof.reshape(-1,4))); V2=np.zeros((n,K,4)); V2[...,:3]=V; TR=np.zeros((n,4))
        for i in range(n):
            if qs[i] in tv: t0=tv[qs[i]]
            else:
                with torch.no_grad(): t0=np.mean([m(pj(X[S[i]['e0']]))[:,0].numpy() for m in ms],0)
            TR[i]=t0; V2[i,:,3]=((t0-t0.mean())[:,None]*A0[i]).sum(0)
        class N4(Net): pass
        T=lambda x,i:torch.tensor(x[i],dtype=torch.float32); w=torch.zeros(4,requires_grad=True); o=torch.optim.Adam([w],lr=.05)
        for _ in range(300): o.zero_grad(); L=-(torch.log_softmax((T(V2,tr)@w).masked_fill(T(M,tr)==0,-1e9),1).masked_fill(T(M,tr)==0,0)*T(Y,tr)).sum(1).mean()+.02*(w**2).sum(); L.backward(); o.step()
        R['pretrained']=np.where(M[te]>0,V2[te]@w.detach().numpy(),-1e9); R['w']=w.detach().numpy().round(2); R['trust']=TR[te]
    return te,R
if __name__=='__main__':
    print('splits',n,'right answer proposed',int(has.sum()),'SHUFFLED CONTROL' if SH else '',flush=True); names=['votes','linear','mlp']+([] if SH else ['pretrained']); Q={k:np.zeros(n) for k in names}; Lg={k:np.zeros(n) for k in names}; TR=np.zeros((n,4))
    with ProcessPoolExecutor(4) as ex:
        for te,R in ex.map(one,range(10)):
            for k in names: Q[k][te]=credit(R[k],Y[te],M[te])
            if 'trust' in R: TR[te]=R['trust']; print('fold weights',R['w'],'linear wd',R['linear_wd'],'mlp wd',R['mlp_wd'],flush=True)
    rng=np.random.default_rng(0); I=rng.integers(0,n,(20000,n)); ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(e.mean(),*np.percentile(e[I].mean(1),[2.5,97.5]))
    Q['first vote']=credit(V[...,0],Y,M); Q['one-round vote']=credit(V[...,1],Y,M); Q['frozen rule']=credit(.1*V[...,0]+.3*V[...,2],Y,M); Q['debate']=np.array([w['debate'] for w in S])
    for k,v in Q.items(): print(f'{k:15s} right {v.mean():.3f} | minus votes-only {ci(v-Q["votes"])} | minus debate {ci(v-Q["debate"])} | '+' '.join(f'{s} {v[[w["set"]==s for w in S]].mean():.3f}' for s in('03','05','11','14')))
    if not SH:
        W=[(TR[a,i],TR[a,j]) for a,w in enumerate(S) for i in range(4) for j in range(4) if w['l0'][i]==w['g']!=w['l0'][j]]; print('same question, right agent gets more trust than wrong one: %.3f of %d pairs'%(np.mean([(x>y)+.5*(x==y) for x,y in W]),len(W)))
        json.dump({k:v.tolist() for k,v in Q.items()},open('scores.json','w'))
