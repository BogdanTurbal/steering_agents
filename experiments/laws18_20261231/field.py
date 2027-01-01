"""One hidden field per question. Pull on option o:  e = theta*log pi(o) + sigma*eps(o) + tau*right
pi = how often a lone agent gives o (Dirichlet posterior from all lone answers we have), eps = shared pull not visible in lone answers. Same field for every agent, round and task type.
Fitted jointly by simulated likelihood on debates, solo re-checks, blind comparisons, challenges. Test = held-out questions."""
import json,sys,collections,hashlib,math,numpy as np,torch
torch.set_num_threads(2); A=json.load(open('all.json')); G=A['gold']; M=sys.argv[1]; R=int(sys.argv[2]) if len(sys.argv)>2 else 192; KO=8; E='../'; rng=np.random.default_rng(0); TY=['debate round 1','debate later','solo re-check','blind comparison','challenge']
lone=collections.defaultdict(collections.Counter); tr=[]   # q,type,own,peers[],options,choice
def lb(x): return (x.get('parsed') or {}).get('label')
deb=[w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0]]
if M=='Qwen4':
    for w in A['first']: lone[w['q']].update(w['l'])
    for l in open(E+'split155_20261230/judge.jsonl'):
        x=json.loads(l); k=x['key'].split('|')
        if k[0]=='fresh' and lb(x): lone[k[1]][lb(x)]+=1
else:
    for q,v in json.load(open('samples.json')).items(): lone[q].update(v)
    for w in deb: lone[w['q']].update(w['H'][0])
for w in deb:
    for t in range(len(w['H'])-1):
        x,y=w['H'][t],w['H'][t+1]
        if None in x or len(set(x))==1: continue
        for i in range(4):
            if y[i] in x: tr.append((w['q'],int(t>0),x[i],[x[j] for j in range(4) if j!=i],sorted(set(x)),y[i]))
if M=='Qwen4':
    for w in A['firm']:
        if len(set(w['l0']))==1: continue
        O=sorted(set(w['l0'])|{s for s in w['s'] if s})
        for i in range(4):
            if w['s'][i] in set(w['l0']): tr.append((w['q'],2,w['l0'][i],[],sorted(set(w['l0'])),w['s'][i]))
    for f in ('split155_20261230/judge.jsonl','confirm31_20261230/records.jsonl'):
        for l in open(E+f):
            x=json.loads(l); k=x['key'].split('|')
            if k[0]=='duel' and lb(x) in('A','B'): tr.append((k[1],3,None,[],[k[2],k[3]],k[2] if lb(x)=='A' else k[3]))
    for l in open(E+'challenge15_20261231/records.jsonl'):
        x=json.loads(l); _,q,a,own,riv=x['key'].split('|')
        if lb(x) in(own,riv): tr.append((q,4,own,[],[own,riv],lb(x)))
qs=sorted({z[0] for z in tr}); qx={q:i for i,q in enumerate(qs)}; opt={q:sorted({o for z in tr if z[0]==q for o in z[4]})[:KO] for q in []}
tmp=collections.defaultdict(set)
for z in tr: tmp[z[0]]|=set(z[4])
opt={q:sorted(v)[:KO] for q,v in tmp.items()}; tr=[z for z in tr if set(z[4])<=set(opt[z[0]])]
n=len(tr); qi=torch.tensor([qx[z[0]] for z in tr]); ty=torch.tensor([z[1] for z in tr]); F=np.zeros((n,KO,4),np.float32)
for a,z in enumerate(tr):
    for j,o in enumerate(opt[z[0]]): F[a,j]=[z[2]==o,z[3].count(o),o in z[4],o==z[5]]
F=torch.tensor(F); al=np.full((len(qs),KO),.05)
for q in qs:
    for j,o in enumerate(opt[q]): al[qx[q],j]+=lone[q][o]
LP=torch.tensor(np.log(np.maximum(rng.gamma(np.repeat(al[:,None],R,1)),1e-12)),dtype=torch.float32); LP=LP-LP.mean(2,keepdim=True); EPS=torch.tensor(rng.normal(size=(len(qs),R,KO)),dtype=torch.float32)
RT=torch.tensor([[float(j<len(opt[q]) and opt[q][j]==G[q]) for j in range(KO)] for q in qs]); tst=torch.tensor([int(hashlib.md5(q.encode()).hexdigest(),16)%4==3 for q in qs])
NP=['own r1','peers r1','own later','peers later','own solo','own challenge','field scale in comparisons','theta (popularity alone)','sigma (hidden shared pull)','tau (right answer)']
def ll(p,use):
    k1,c1,k2,c2,ks,kc,sd,th,sg,ta=p; own=torch.stack([k1,k2,ks,0*k1,kc])[ty]; pe=torch.stack([c1,c2,0*c1,0*c1,0*c1])[ty]; sc=torch.where(ty==3,sd,torch.ones(()))
    e=(th*LP if use[0] else 0*LP)+(sg*EPS if use[1] else 0)+(ta*RT[:,None] if use[2] else 0); u=(own[:,None]*F[...,0]+pe[:,None]*F[...,1])[:,None]+sc[:,None,None]*e[qi]; u=u.masked_fill(F[:,None,:,2]==0,-1e9); lp=(torch.log_softmax(u,2).masked_fill(F[:,None,:,2]==0,0)*F[:,None,:,3]).sum(2); return torch.zeros(len(qs),R).index_add(0,qi,lp)
def marg(T): return torch.logsumexp(T,1)-math.log(R)
cnt=torch.bincount(qi,minlength=len(qs)).float(); out={}
def run(use,B=None):
    w=(~tst).float() if B is None else torch.bincount(torch.tensor(B),minlength=len(qs)).float(); p=torch.tensor([1.5,1.3,1.,1.,1.5,1.5,1.,.3,.8,.5],requires_grad=True); o=torch.optim.LBFGS([p],max_iter=30,line_search_fn='strong_wolfe',tolerance_change=1e-6)
    def c(): o.zero_grad(); L=-(marg(ll(p,use))*w).sum()/(cnt*w).sum()+1e-4*(p**2).sum(); L.backward(); return L
    o.step(c); return p.detach()
if __name__=='__main__':
    print(M,len(qs),'questions,',n,'choices',{TY[k]:int((ty==k).sum()) for k in range(5)},flush=True); gain={}
    for nm,use in(('no field',(0,0,0)),('right answer only',(0,0,1)),('popularity',(1,0,0)),('popularity + right (V6-like)',(1,0,1)),('hidden pull + right',(0,1,1)),('popularity + hidden pull',(1,1,0)),('all three',(1,1,1))):
        p=run(use)
        with torch.no_grad(): m=marg(ll(p,use)); gain[nm]=(m[tst]).numpy()
        z=p.numpy().round(2); z=[v if ('theta' not in k or use[0]) and ('sigma' not in k or use[1]) and ('tau' not in k or use[2]) else '-' for k,v in zip(NP,z.tolist())]; print(f'{nm:30s} held-out error {-gain[nm].sum()/cnt[tst].sum().item():.4f} | theta {z[7]} sigma {z[8]} tau {z[9]} | own/peers r1 {z[0]}/{z[1]} later {z[2]}/{z[3]} solo {z[4]} challenge {z[5]} scale {z[6]}',flush=True); out[nm]=p.tolist()
    c=cnt[tst].numpy(); I=rng.integers(0,len(c),(5000,len(c)))
    for a,b in(('all three','popularity + right (V6-like)'),('all three','hidden pull + right'),('all three','popularity + hidden pull')): g=gain[a]-gain[b]; z=g[I].sum(1)/c[I].sum(1); print(f'  {a} vs {b}: gain {g.sum()/c.sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]')
    json.dump(out,open(f'field_{M}.json','w'))
