"""The shared-pull model, fitted ONLY on Qwen4 debates, predicts experiments it never saw. No refitting."""
import json,collections,re,numpy as np
k1,c1,k2,c2,tau,sg=1.92,1.79,1.34,1.17,.83,1.19; r=np.random.default_rng(0); N=400000; sig=lambda x:1/(1+np.exp(-x)); A=json.load(open('all.json')); G=A['gold']; dl=tau+sg*(r.normal(size=N)-r.normal(size=N)); I=lambda x:'%.3f [%.3f, %.3f]'%(x.mean(),*np.percentile(np.array(x)[r.integers(0,len(x),(5000,len(x)))].mean(1),[2.5,97.5]))
def show(n,pred,real): print(f'{n:62s} predicted {pred:.3f} | measured {I(np.array(real,float))} (n={len(real)})')
# 1 comparisons: right vs wrong option, no own answer, no peers
def duel(f,pre):
    d=collections.defaultdict(list)
    for l in open(f):
        x=json.loads(l); k=x['key'].split('|')
        if k[0]!=pre: continue
        lab=(x.get('parsed') or {}).get('label')
        if lab not in('A','B'): continue
        q=k[1]; u,v=k[2],k[3]; d[(q,)+tuple(sorted((u,v)))].append(u if lab=='A' else v)
    return d
for nm,f,pre in(('800-question set','../confirm31_20261230/records.jsonl','duel'),('155 splits','../split155_20261230/judge.jsonl','duel')):
    d=duel(f,pre); s=[];ag=[]
    for (q,u,v),z in d.items():
        if len(z)>=6: ag.append(np.mean([z[i]==z[j] for i in range(len(z)) for j in range(i)]))
        if G[q] in(u,v) and len(z)>=6: s.append(np.mean([x==G[q] for x in z]))
    p=sig(dl); w=sig(sg*(r.normal(size=N)-r.normal(size=N))); show(f'blind comparison picks right ({nm})',p.mean(),s); sh=len(s)/len(ag); show(f'two blind comparisons agree ({nm})',sh*(p*p+(1-p)**2).mean()+(1-sh)*(w*w+(1-w)**2).mean(),ag)
# 2 challenge: own answer against one rival, no peers (first-round stubbornness)
R=collections.defaultdict(list); byq=collections.defaultdict(list)
for l in open('../challenge15_20261231/records.jsonl'):
    x=json.loads(l); _,q,a,own,riv=x['key'].split('|'); lab=(x.get('parsed') or {}).get('label'); R['right' if riv==G[q] else 'wrong, agent right' if own==G[q] else 'wrong, agent wrong'].append(lab==riv)
show('challenge: switch to a right rival',sig(dl-k1).mean(),R['right']); show('challenge: right agent switches to a wrong rival',sig(-dl-k1).mean(),R['wrong, agent right']); show('challenge: wrong agent switches to a wrong rival',sig(sg*(r.normal(size=N)-r.normal(size=N))-k1).mean(),R['wrong, agent wrong'])
# 3 the wall: accuracy if the shared pull were known exactly
W=[(sorted(set(w['l'])),G[w['q']]) for w in A['first'] if len(set(w['l']))>1]; hit=[]
for O,g in W: e=sg*r.normal(size=(400,len(O)))+tau*np.array([o==g for o in O]); hit.append((np.array(O)[e.argmax(1)]==g).mean())
print('ceiling on splits if the pull were read perfectly: %.3f; right answer proposed at all: %.3f; %d splits'%(np.mean(hit),np.mean([g in O for O,g in W]),len(W))); print('question pulls towards the right answer over a given rival: %.3f'%(dl>0).mean())
