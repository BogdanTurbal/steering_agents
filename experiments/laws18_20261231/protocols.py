"""Same hidden pull, different pressure: predicted accuracy of different protocols on the same 155 questions vs measured. Pull (tau, sigma) from debates only."""
import json,collections,numpy as np; exec(open('causal_io.py').read()); A=json.load(open('all.json')); W=[w for w in A['deb'] if w['model']=='Qwen4' and w['q'] in {k.split('|')[1] for k in r0 if k.startswith('r0|')} and len(set(w['H'][0]))>1]; tau,sg=.83,1.19; r=np.random.default_rng(0); N=600
sol=load(b+'solo.jsonl'); deb=load(b+'debate.jsonl'); du=collections.defaultdict(list)
for k,v in load(b+'judge.jsonl').items():
    z=k.split('|')
    if z[0]=='duel' and v in ('A','B'): du[z[1]].append(z[2] if v=='A' else z[3])
def cr(h,g): c=collections.Counter(x for x in h if x); m=max(c.values()); t=[o for o in c if c[o]==m]; return (g in t)/len(t)
def run(k1,J1,k2,J2,T):
    out=[]
    for w in W:
        O=sorted(set(w['H'][0])); g=gold[w['q']]; e=sg*r.normal(size=(N,len(O)))+tau*np.array([o==g for o in O]); S=np.tile([O.index(x) for x in w['H'][0]],(N,1)); S0=np.eye(len(O))[S].sum(1)
        for t in range(T): H=np.eye(len(O))[S]; k,J=(k1,J1) if t==0 else (k2,J2); u=k*H+J*(H.sum(1,keepdims=True)-H)+e[:,None]; S=(u+r.gumbel(size=u.shape)).argmax(2)
        c=np.eye(len(O))[S].sum(1)+1e-3*S0; m=c>=c.max(1,keepdims=True)-1e-9; out.append((m[:,O.index(g)]/m.sum(1)).mean() if g in O else 0.)
    return np.mean(out)
def duel(n):
    out=[]
    for w in W:
        c=collections.Counter(w['H'][0]).most_common(); O=[c[0][0],c[1][0]]; g=gold[w['q']]
        if g not in O: out.append(0.); continue
        e=sg*r.normal(size=(N,2))+tau*np.array([o==g for o in O]); p=1/(1+np.exp(e[:,1]-e[:,0])); x=r.binomial(n,p); a=np.where(x*2==n,.5,(x*2>n)); out.append(a.mean() if O[0]==g else 1-a.mean())
    return np.mean(out)
ci=lambda v:'%.3f [%.3f, %.3f]'%(np.mean(v),*np.percentile(np.array(v)[r.integers(0,len(v),(8000,len(v)))].mean(1),[2.5,97.5])); G=lambda N_,ph,t:[cr([N_.get(f"{w['q']}#t0|{t+1}|rev:{ph}|a{i}") for i in range(1,5)],gold[w['q']]) for w in W]
print(len(W),'splits. First vote',ci([cr(w['H'][0],gold[w['q']]) for w in W]))
for nm,p,m in(('debate, 1 round',run(1.92,1.79,1.34,1.17,1),G(deb,'debate',1)),('debate, 5 rounds',run(1.92,1.79,1.34,1.17,5),G(deb,'debate',5)),('votes only, 1 round (own +0.83)',run(2.75,1.79,2.17,1.17,1),G(lab,'labels',1)),('votes only, 5 rounds',run(2.75,1.79,2.17,1.17,5),G(lab,'labels',5)),('alone, 1 round (no pressure)',run(2.75,0,2.75,0,1),G(sol,'solo',1)),('alone, 5 rounds',run(2.75,0,2.75,0,5),G(sol,'solo',5)),('new agent compares top two, 8 votes',duel(8),[cr(du[w['q']],gold[w['q']]) if du[w['q']] else 0 for w in W])): print(f'  {nm:38s} predicted {p:.3f} | measured {ci(m)}')
