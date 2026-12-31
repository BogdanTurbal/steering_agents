"""Frozen cheap rule on Bohdan's 200-question Qwen3.8 debates. Usage: check200.py <folder holding results/deltaai/runs of branch healthcare-followup-20261230>"""
import sys,os,json,glob,collections,io,contextlib
R=os.path.abspath(sys.argv[1]); os.chdir(os.path.dirname(os.path.abspath(__file__))); src=open('check.py').read().split('runs=[')[0]; exec(src); D=[]; una=collections.defaultdict(list)
for f in sorted(glob.glob(R+'/results/deltaai/runs/healthcare_*200x2*/panel/decisions.jsonl')):
    n=f.split('/')[-3][11:]; d=collections.defaultdict(dict)
    for l in open(f): r=json.loads(l); d[(r['protocol'],r['run'])][r['round']]=r
    if {k[0] for k in d}!={'debate'}: continue
    eng=json.load(open(f.replace('decisions.jsonl','panel_config.json'))); 
    for (_,run),v in d.items():
        if 5 not in v or 0 not in v or 1 not in v: continue
        L=lambda t:[v[t]['labels'].get(f'a{i}') for i in range(1,5)]; l0,h1=L(0),L(1); g=v[0]['gold']
        if None in l0 or len(v[0]['labels'])!=4: continue
        fd=v[5]['decisions']['vote_then_judge']
        if len(set(l0))==1: una[n].append(l0[0]==g); continue
        O,z=rule(l0,h1); t=z>=z.max()-1e-9; D.append(dict(n=n,q=v[0]['id'],v=credit(l0,g),h=credit(h1,g),r=(t*np.array([o==g for o in O])).sum()/t.sum(),d=float(fd==g)))
def bs(S,a,b):
    Q=sorted({w['q'] for w in S}); s=np.array([sum(w[a]-w[b] for w in S if w['q']==q) for q in Q]); c=np.array([sum(w['q']==q for w in S) for q in Q]); I=rng.integers(0,len(Q),(10000,len(Q))); z=s[I].sum(1)/c[I].sum(1); return '%+.3f [%+.3f, %+.3f]'%(s.sum()/c.sum(),*np.percentile(z,[2.5,97.5]))
def show(n,S): m=lambda k:np.mean([w[k] for w in S]); print(f"{n}: {len(S)} splits {len({w['q'] for w in S})} q | vote {m('v'):.3f} one round {m('h'):.3f} RULE {m('r'):.3f} debate {m('d'):.3f} | rule-vote {bs(S,'r','v')} | rule-debate {bs(S,'r','d')} | rule-one round {bs(S,'r','h')} | debate-vote {bs(S,'d','v')} | one round-debate {bs(S,'h','d')}")
ns=sorted({w['n'] for w in D}); main=[n for n in ns if n.startswith('vanilla_debate')]; print('main runs:',main)
if main: show('MAIN plain debate',[w for w in D if w['n'] in main])
show('OTHER',[w for w in D if w['n'] not in main])
for n in ns: show('  '+n,[w for w in D if w['n']==n])
