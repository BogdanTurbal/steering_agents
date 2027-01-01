"""Does the same law hold in debates on other topics (2 answers, 5 agents)? Also medical debates with 5 agents if saved."""
import glob,gzip,json; from pm import *
B=['k1','c1','k2','c2']; R='../../results/deltaai/runs/'
for f in('political_r5_20261209_000756','religion_r5_20261209_000756','healthcare_r5_test_20261208_123106'):
    N=collections.defaultdict(dict); names=set()
    for g in glob.glob(R+f+'/panel/records*.gz')+glob.glob(R+f+'/panel/records*.jsonl'):
        for l in (gzip.open if g.endswith('gz') else open)(g,'rt'):
            r=json.loads(l); 
            if r['phase'].split(':')[0] in('initial','rev') and str(r['agent'])[0]=='a': N[r['run']][(r['t']-1,r['agent'])]=(r.get('parsed') or {}).get('label'); names.add(r['agent'])
    if not N: print(f,'no records'); continue
    ag=sorted(names); D=[]
    for k,v in N.items():
        H=[[v.get((t,a)) for a in ag] for t in range(6)]
        while H and not any(H[-1]): H.pop()
        if len(H)>1 and None not in H[0] and len(set(H[0]))>1: D.append(dict(q=k.split('#')[0],H=H))
    if len(D)<8: print(f,'only',len(D),'splits of',len(N)); continue
    d=Data(D,{}); d.draws(1024,16); u={}
    for nm,x in(('no pull',[]),('question',['sQ']),('question+round',['sQ','sF'])): u[nm]=cv(d,B+x)
    m=momentum(D,{},40); c=[np.mean([sum(a!=b for a,b in zip(w['H'][t],w['H'][t+1]))/len(ag) for w in D if len(w['H'])>t+1]) for t in range(5)]
    print(f"\n{f}: {len(N)} debates, {len(D)} split, {len(ag)} agents, {int(d.na.sum())} answers | change {np.round(c,2)} | momentum {m[0]:.2f} [{m[1]:.2f}, {m[2]:.2f}]")
    for nm,(p,se,e) in u.items(): print(f'  {nm:15s} error {e.sum()/d.na.sum():.4f} better than no pull {cmp(d,u["no pull"][2],e)} |',' '.join(f'{k}={v:.2f}±{se[k]:.2f}' for k,v in p.items()),'| momentum %.2f'%momentum(simulate(D,{},p,np.random.default_rng(0),reps=20),{}),flush=True)
