"""Is the pull stronger on some questions than on others? pull scale of a question = exp(h*v - h^2), v~N(0,1) (same average variance). Also: does the round pull weaken over rounds?"""
import pm; from pm import *; from runs import *
src=open('pm.py').read(); src=src.replace("ZQ,ZR,ZF,ZA=d.Z;","ZQ,ZR,ZF,ZA=d.Z\n    if torch.is_tensor(p.get('h')): ZQ=ZQ*torch.exp(p['h']*d.V-p['h']**2)[:,:,None]\n    if torch.is_tensor(p.get('fd')): ZF=ZF*torch.exp(-p['fd']*d.t.float())[:,None,None]\n    if torch.is_tensor(p.get('hf')): ZF=ZF*torch.exp(p['hf']*d.VF-p['hf']**2)[:,:,None]\n   ",1).replace("sA=0.,**","sA=0.,h=0.,fd=0.,hf=0.,**",1).replace("ST=dict(","ST=dict(h=.4,fd=.1,hf=.4,",1); exec(src)
def prep(D,G,M=1024,F=16): d=Data(D,G); d.draws(M,F); g=torch.Generator().manual_seed(9); d.V=torch.randn(d.nq,M,generator=g).to(dev); d.VF=torch.randn(d.n,F,generator=g).to(dev); return d
P=['k1','c1','k2','c2','tau','sQ','sF']
def sim2(D,G,p,seed,reps=8):
    rng=np.random.default_rng(seed); out=[]; h,fd,hf=(abs(p.get(k,0.)) if k!='fd' else p.get(k,0.) for k in('h','fd','hf'))
    for _ in range(reps):
        zq={}; sc={}
        for w in D:
            O=sorted(set(w['H'][0])); n=len(O); z=zq.setdefault(w['q'],{}); m=sc.setdefault(w['q'],np.exp(h*rng.normal()-h*h)); s=np.array([m*p['sQ']*z.setdefault(o,rng.normal())+p['tau']*(o==G[w['q']]) for o in O]); H=[[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a=np.array(H[-1])
                if len(set(H[-1]))==1: H.append(H[-1]); continue
                on=np.eye(n)[a]; c=on.sum(0); k,cc=(p['k1'],p['c1']) if t==0 else (p['k2'],p['c2']); u=np.where(c>0,k*on+cc*(c-on)+s+p['sF']*np.exp(-fd*t+hf*rng.normal()-hf*hf)*rng.normal(size=n),-1e9); H.append((u+rng.gumbel(size=u.shape)).argmax(1).tolist())
            out.append({**w,'H':[[O[i] for i in x] for x in H]})
    return out
ch=lambda D:np.round([np.mean([np.mean([a!=b for a,b in zip(w['H'][t],w['H'][t+1])]) for w in D if len(w['H'])>t+1]) for t in range(5)],3).tolist()
D3,G=load('Qwen3.8'); D4,_=load('Qwen4'); oth=[w for n in PROMPTS if 'split' not in n for w in run(n) if len(w['H'])==6]
for nm,D in(('Qwen3.8 plain',D3),('Qwen4 plain',D4)):
    d=prep(D,G); print(f'\n{nm}: real momentum {momentum(D,G):.2f}, changes per round {ch(D)}'); e0=None
    for n,x in(('formula',[]),('uneven question pull',['h']),('round pull fades',['fd']),('uneven round pull',['hf'])):
        p,s,e=cv(d,P+x); e0=e if e0 is None else e0; S=sim2(D,G,p,0); extra=f' | other set-ups: momentum {momentum(sim2(oth,G,p,1,2),G):.2f}' if D is D3 else ''; print(f"  {n:22s} better by {cmp(d,e0,e)} | "+' '.join(f'{k}={p[k]:.2f}±{s[k]:.2f}' for k in x+['sQ','sF'])+f' | momentum {momentum(S,G):.2f} changes {ch(S)}'+extra,flush=True)
print('other set-ups, real momentum %.2f'%momentum(oth,G))
