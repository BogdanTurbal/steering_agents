"""Unified pull e = theta*log pi + sigma*eps + tau*right (joint fit). Predicted accuracy per protocol on the 155 questions, and the limit on all Qwen4 splits."""
import json,collections,numpy as np,contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('protocols.py').read().split("print(len(W),'splits")[0])
p=json.load(open('field_Qwen4.json'))['all three']; k1,J1,k2,J2,ks,kc,sd,th,sg,ta=p; print('own1 %.2f peers1 %.2f own2 %.2f peers2 %.2f alone %.2f scale %.2f theta %.2f sigma %.2f tau %.2f'%(k1,J1,k2,J2,ks,sd,th,sg,ta)); lone=collections.defaultdict(collections.Counter)
for w in A['first']: lone[w['q']].update(w['l'])
def field(q,O,g,N,extra=True):
    a=np.array([.05+lone[q][o] for o in O]); l=np.log(np.maximum(r.gamma(np.tile(a,(N,1))),1e-12)); return th*(l-l.mean(1,keepdims=True))+sg*r.normal(size=(N,len(O)))+ta*np.array([o==g for o in O])
def run(k1,J1,k2,J2,T):
    out=[]
    for w in W:
        O=sorted(set(w['H'][0])); g=gold[w['q']]; e=field(w['q'],O,g,N); S=np.tile([O.index(x) for x in w['H'][0]],(N,1)); S0=np.eye(len(O))[S].sum(1)
        for t in range(T): H=np.eye(len(O))[S]; k,J=(k1,J1) if t==0 else (k2,J2); u=k*H+J*(H.sum(1,keepdims=True)-H)+e[:,None]; S=(u+r.gumbel(size=u.shape)).argmax(2)
        c=np.eye(len(O))[S].sum(1)+1e-3*S0; m=c>=c.max(1,keepdims=True)-1e-9; out.append((m[:,O.index(g)]/m.sum(1)).mean() if g in O else 0.)
    return np.mean(out)
def duel(n):
    out=[]
    for w in W:
        c=collections.Counter(w['H'][0]).most_common(); O=[c[0][0],c[1][0]]; g=gold[w['q']]
        if g not in O: out.append(0.); continue
        e=sd*field(w['q'],O,g,N); x=r.binomial(n,1/(1+np.exp(e[:,1]-e[:,0]))); a=np.where(x*2==n,.5,(x*2>n)); out.append(a.mean() if O[0]==g else 1-a.mean())
    return np.mean(out)
def lim(Ws):
    b=[]
    for q,O in Ws: g=gold[q]; e=field(q,O,g,2000); b.append((np.array(O)[e.argmax(1)]==g).mean() if g in O else 0)
    return np.mean(b)
v=.83
for nm,pr,m in(('debate, 1 round',run(k1,J1,k2,J2,1),G(deb,'debate',1)),('debate, 5 rounds',run(k1,J1,k2,J2,5),G(deb,'debate',5)),('votes only, 1 round',run(k1+v,J1,k2+v,J2,1),G(lab,'labels',1)),('votes only, 5 rounds',run(k1+v,J1,k2+v,J2,5),G(lab,'labels',5)),('alone, 1 round',run(ks,0,ks,0,1),G(sol,'solo',1)),('alone, 5 rounds',run(ks,0,ks,0,5),G(sol,'solo',5)),('new agent compares top two, 8 votes',duel(8),[cr(du[w['q']],gold[w['q']]) if du[w['q']] else 0 for w in W])): print(f'  {nm:38s} predicted {pr:.3f} | measured {ci(m)}')
al=[(w['q'],sorted(set(w['l']))) for w in A['first'] if len(set(w['l']))>1]; al2=[z for z in al if z[0] in {w['q'] for w in A['deb'] if w['model']=='Qwen4'}]; dv=[cr((w['H'])[-1],gold[w['q']]) for w in A['deb'] if w['model']=='Qwen4' and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]
print('limit if the pull were read perfectly: %.3f on 155 questions, %.3f on all %d splits | right answer proposed %.3f | debate %.3f (%d finished splits)'%(lim([(w['q'],sorted(set(w['H'][0]))) for w in W]),lim(al2),len(al2),np.mean([gold[q] in O for q,O in al2]),np.mean(dv),len(dv)))
