"""Frozen cheap rule (experiment 14) on saved Qwen3.8-27B debates. No fitting."""
import json,gzip,glob,collections,re,numpy as np
rng=np.random.default_rng(0); gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
C=lambda v:collections.Counter(x for x in v if x)
def credit(v,g): c=C(v); m=max(c.values()); t=[o for o in c if c[o]==m]; return (g in t)/len(t)
def rule(l0,h1,k=(1.32,1.1,2.29,3.5)):
    O=sorted(set(l0)|{x for x in h1 if x}); e=np.zeros(len(O))
    for i in range(4): u=np.array([k[0]*(l0[i]==o)+(0,*k[1:])[sum(l0[j]==o for j in range(4) if j!=i)] for o in O]); p=np.exp(u-u.max()); e+=p/p.sum()
    return O,np.array([.1*l0.count(o)+.3*h1.count(o) for o in O])-.3*e
runs=['vanilla_debate_20261218_005947','r5_4agents_20261218_082741','top_accuracy_debate_20261220_201210','ac_greedy_debate_20261220_201210','sc_greedy_debate_20261220_201210','ac_greedy_debate_anon_20261220_231441','prompt_ac_greedy_debate_20261220_233658','prompt96_ac_greedy_debate_20261221_013457']; D=[];una=collections.defaultdict(list)
for n in runs:
    d=collections.defaultdict(dict); msg=''
    for f in glob.glob(f'../../results/deltaai/runs/healthcare_{n}/panel/records*.gz'):
        for l in gzip.open(f,'rt'):
            r=json.loads(l); d[r['run'].split('#')[0]][(r['t']-1,r['phase'].split(':')[0],r['agent'])]=(r.get('parsed') or {}).get('label')
            if r['t']==2 and not msg: msg=str(r.get('messages'))
    ag=sorted({k[2] for v in d.values() for k in v if k[0]==0 and re.fullmatch(r'a\d',k[2])}); print(n,'agents',ag,'peers shown as',sorted(set(re.findall(r'(?:Peer|Agent|Doctor)\s?\w+',msg)))[:4])
    for q,v in d.items():
        l0=[v.get((0,'initial',a)) for a in ag]; h1=[v.get((1,'rev',a)) for a in ag]; h5=[v.get((5,'rev',a)) for a in ag]
        if None in l0 or not any(h1) or not any(h5): continue
        if len(set(l0))==1: una[n].append(l0[0]==gold[q]); continue
        m=C(h5).most_common(); o=[x for k,x in v.items() if k[1]=='orch']; fd=m[0][0] if len(m)==1 or m[0][1]>m[1][1] else (o[-1] if o else None); g=gold[q]; dd=float(fd==g) if fd else credit(h5,g); s={}
        for nm,k in(('r',(1.32,1.1,2.29,3.5)),('r2',(1.15,1.59,2.60,3.37))): O,z=rule(l0,h1,k); t=z>=z.max()-1e-9; s[nm]=(t*np.array([o_==g for o_ in O])).sum()/t.sum()
        nr=next((t for t in range(1,6) if len({v.get((t,'rev',a)) for a in ag})==1),5); D.append(dict(n=n,q=q,v=credit(l0,g),h=credit(h1,g),d=dd,nr=nr,**s))
def bs(S,a,b):
    Q=sorted({w['q'] for w in S}); G={q:[w[a]-w[b] for w in S if w['q']==q] for q in Q}; s=np.array([sum(G[q]) for q in Q]); c=np.array([len(G[q]) for q in Q]); I=rng.integers(0,len(Q),(10000,len(Q))); z=s[I].sum(1)/c[I].sum(1); return '%+.3f [%+.3f, %+.3f]'%(s.sum()/c.sum(),*np.percentile(z,[2.5,97.5]))
def show(n,S): m=lambda k:np.mean([w[k] for w in S]); print(f"{n}: {len(S)} splits, {len({w['q'] for w in S})} questions | vote {m('v'):.3f} one round {m('h'):.3f} RULE {m('r'):.3f} debate {m('d'):.3f} | rule-vote {bs(S,'r','v')} | rule-debate {bs(S,'r','d')} | rule-one round {bs(S,'r','h')} | debate-vote {bs(S,'d','v')} | refit-expectation rule {m('r2'):.3f} | mean rounds to agreement {m('nr'):.1f}")
show('MAIN pooled',D); show('plain agents only (first two runs)',[w for w in D if w['n'] in runs[:2]]); [show(n,[w for w in D if w['n']==n]) for n in runs]
