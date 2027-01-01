"""1) 4-agent formula applied unchanged to 5-agent debates on other questions. 2) range for the effect of hiding peers' reasons (bootstrap by question)."""
import glob,gzip,json; from pm import *
B=['k1','c1','k2','c2']; f='../../results/deltaai/runs/healthcare_r5_test_20261208_123106'; N=collections.defaultdict(dict)
for g in glob.glob(f+'/panel/records*.gz')+glob.glob(f+'/panel/records*.jsonl'):
    for l in (gzip.open if g.endswith('gz') else open)(g,'rt'):
        r=json.loads(l)
        if r['phase'].split(':')[0] in('initial','rev') and str(r['agent'])[0]=='a': N[r['run']][(r['t']-1,r['agent'])]=(r.get('parsed') or {}).get('label')
D5=[]
for k,v in N.items():
    H=[[v.get((t,f'a{i}')) for i in range(1,6)] for t in range(6)]
    while H and not any(H[-1]): H.pop()
    if len(H)>1 and None not in H[0] and len(set(H[0]))>1: D5.append(dict(q=k.split('#')[0],H=H))
print(open(glob.glob('../../results/deltaai/runs/healthcare_r5_test_20261208_123106/panel/panel_config.json')[0]).read()[:300] if glob.glob('../../results/deltaai/runs/healthcare_r5_test_20261208_123106/panel/panel_config.json') else 'no config')
D4,G=load('Qwen3.8'); q5={w['q'] for w in D5}; tr=[w for w in D4 if w['q'] not in q5]; print(len(q5),'questions with 5 agents,',len(q5&{w['q'] for w in D4}),'also seen with 4 agents and removed from the fit;',sum(w['q'] in G for w in D5),'have a key')
d4=Data(tr,G); d4.draws(1024,16); d5=Data(D5,G); d5.draws(1024,24)
def loss(p):
    with torch.no_grad(): return -loglik(d5,ten(p)).cpu().numpy()
E={}
for n,x in(('no pull',[]),('question',['sQ']),('question+round',['sQ','sF'])): p=fit(d4,B+['tau']+x); E[n]=loss(p); print(f'  fitted on 4 agents, {n:15s} error on 5 agents {E[n].sum()/d5.na.sum():.4f}, better than no pull {cmp(d5,E["no pull"],E[n])} | simulated momentum {momentum(simulate(D5,G,p,np.random.default_rng(0),reps=20),G):.2f}',flush=True)
_,_,e=cv(d5,B+['tau','sQ','sF']); print(f'  fitted on 5 agents (held out)      error {e.sum()/d5.na.sum():.4f}; transferred formula better by {cmp(d5,e,E["question+round"])}')
s=simulate(D5,G,p,np.random.default_rng(1),reps=40); ch=lambda D:[round(float(np.mean([np.mean([a!=b for a,b in zip(w['H'][t],w['H'][t+1])]) for w in D if len(w['H'])>t+1])),2) for t in range(5)]; un=lambda D:np.mean([len(set(w['H'][-1]))==1 for w in D]); print('  answers changed per round: real',ch(D5),'predicted',ch(s),'| ends unanimous: real %.2f predicted %.2f'%(un(D5),un(s)))
src=open('source.py').read(); src=src[src.index('AG=['):src.index("def two(D)")]; exec(src); D=[dict(q=q,H=X[(q,h)],grp=h) for q in qs for h in(0,1)]; d=Data(D,G); d.draws(512,16); fr=B+['tau','sQ','sF']; p=fit(d,fr,groups=fr,ng=2); r=np.random.default_rng(0); b=[fit(d,fr,w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,groups=fr,ng=2,it=12) for _ in range(60)]
print("2) with reasons minus hidden:",' | '.join('%s %+.2f [%+.2f, %+.2f]'%(n,p[n][0]-p[n][1],*np.percentile([z[n][0]-z[n][1] for z in b],[2.5,97.5])) for n in fr))
