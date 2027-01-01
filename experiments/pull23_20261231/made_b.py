"""What is the question's pull made of? Add measured opinions of the same model and see how much hidden pull is left."""
import os
import json,glob; from pm import *
B=['k1','c1','k2','c2','tau']; let=lambda q,o:(ord(o)-69.5)/9
def go(name,D,G,covs):
    d=Data(D,G); d.cov([f for _,f in covs]); d.draws(1024,16); base=B+['sQ','sF']; p,s,e0=cv(d,base); print(f'\n{name}: {len(D)} debates, {d.nq} questions, {int(d.na.sum())} answers\n  {"nothing added":44s} error {e0.sum()/d.na.sum():.4f} | tau {p["tau"]:.2f} | hidden question pull {p["sQ"]:.2f}±{s["sQ"]:.2f} round {p["sF"]:.2f}±{s["sF"]:.2f}',flush=True); ss=p['sQ']
    sets=[(n,[i]) for i,(n,_) in enumerate(covs)]+([('all together',list(range(len(covs))))] if len(covs)>1 else [])
    for n,ix in sets:
        x=[f'x{i}' for i in ix]; p,s,e=cv(d,base+x); _,_,en=cv(d,B+x); print(f'  {n:44s} error {e.sum()/d.na.sum():.4f} better by {cmp(d,e0,e)} | '+' '.join(f'{covs[i][0].split(":")[0]} {p[f"x{i}"]:+.2f}±{s[f"x{i}"]:.2f}' for i in ix)+f' | tau {p["tau"]:.2f} | hidden question pull {p["sQ"]:.2f}±{s["sQ"]:.2f} (explained {1-p["sQ"]**2/max(ss,.01)**2:.0%}) round {p["sF"]:.2f} | without any hidden pull error {en.sum()/d.na.sum():.4f}',flush=True)
D,G=load('Qwen3.8'); sc=collections.defaultdict(collections.Counter)
for f in glob.glob(os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_sc20_vote_confirm200x2_2*/panel/decisions.jsonl'):
    for l in open(f): r=json.loads(l); sc[r['id']].update(x for a,x in r['labels'].items() if x and a not in('a1','a2','a3','a4'))
D=[w for w in D if w['q'] in sc]; print('extra samples per question',np.mean([sum(sc[w['q']].values()) for w in D]))
0 and go('Qwen3.8',D,G,[('popularity: log share in ~32 extra samples',lambda q,o:np.log((sc[q][o]+.5)/(sum(sc[q].values())+5))),('letter: position A-J',let)])
D,G=load('Qwen4'); so=collections.defaultdict(collections.Counter); du=collections.defaultdict(lambda:collections.defaultdict(list))
for f in('split155_20261230/solo','confirm31_20261230/records','validate11_20261231/records'):
    for l in open(f'../{f}.jsonl'):
        r=json.loads(l); k=r['key'].split('|'); x=(r.get('parsed') or {}).get('label')
        if len(k)>2 and k[2]=='rev:solo' and k[1]=='2' and x: so[k[0].split('#')[0]][x]+=1
        if k[0]=='duel' and x in k[2:4]: a,b=k[2:4]; du[k[1]][a].append(float(x==a)-.5); du[k[1]][b].append(float(x==b)-.5)
S=[w for w in D if w['q'] in so]; f0={w['q']:w['H'][0] for w in D}
0 and go('Qwen4, solo re-checks',S,G,[('recheck: log share of 4 solo re-checks',lambda q,o:np.log((so[q][o]+.5)/6)),('letter: position A-J',let)])
S=[w for w in D if w['q'] in du]; go('Qwen4, blind comparisons',S,G,[('blind: share of blind wins -0.5',lambda q,o:float(np.mean(du[q][o])) if du[q][o] else 0.),('recheck: log share of 4 solo re-checks',lambda q,o:np.log((so[q][o]+.5)/6))])
0 and go('Qwen4, all',D,G,[('letter: position A-J',let)])
