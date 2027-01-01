"""a) are the shares stable with more Monte Carlo draws; b) does the round part shrink when peers' reasons are hidden (same 155 questions, same first answers); c) false alarms: round part found in debates simulated without one."""
import json,sys; from pm import *
B=['k1','c1','k2','c2','tau']
print('a) draws check')
for M in('Qwen3.8','Qwen4'):
    D,G=load(M); d=Data(D,G)
    for m,f,s in((512,16,0),(2048,24,1),(4096,24,2)): d.draws(m,f,s); p=fit(d,B+['sQ','sF']); print(' ',M,m,f,{k:round(v,2) for k,v in p.items()},'round share of pull variance %.2f'%(p['sF']**2/(p['sF']**2+p['sQ']**2)),flush=True)
    rng=np.random.default_rng(5); q={**p,'sF':0.}; z=[]
    for s in range(6): x=Data(simulate(D,G,q,rng),G); x.draws(1024,16,s); z.append(fit(x,B+['sQ','sF'])['sF'])
    print('  c) round part found when there is none:',np.round(z,2).tolist(),flush=True)
AG=['a1','a2','a3','a4']; r0={}; X={}
for l in open('../recognition_qwen4_20261230/records.jsonl'):
    r=json.loads(l); k=r['key'].split('|')
    if k[0]=='r0': r0[(k[1],k[2])]=(r.get('parsed') or {}).get('label')
for g,p in((0,'debate'),(1,'labels')):
    N={}
    for l in open(f'../split155_20261230/{p}.jsonl'): r=json.loads(l); N[r['key']]=(r.get('parsed') or {}).get('label')
    for q in sorted({k.split('#')[0] for k in N}):
        H=[[r0.get((q,a)) for a in AG]]
        for t in range(2,7):
            h=[N.get(f'{q}#t0|{t}|rev:{p}|{a}') for a in AG]
            if not any(h): break
            H.append(h)
        X[(q,g)]=H
qs=sorted({q for q,_ in X if (q,0) in X and (q,1) in X}); _,G=load('Qwen4')
def two(D): return D,Data(D,G)
print('\nb) reasons hidden,',len(qs),'questions')
for nm,g in(('all reasons',[0]),("peers' reasons hidden",[1])):
    D=[dict(q=q,H=X[(q,h)],grp=0) for q in qs for h in g]; d=Data(D,G); d.draws(2048,24); p0,_,e0=cv(d,B+['sQ']); p,se,e=cv(d,B+['sQ','sF']); print(f'  {nm:22s} {int(d.na.sum())} answers | round part helps by {cmp(d,e0,e)} |',' '.join(f'{k}={v:.2f}±{se[k]:.2f}' for k,v in p.items()),flush=True)
D=[dict(q=q,H=X[(q,h)],grp=h) for q in qs for h in(0,1)]; d=Data(D,G); d.draws(2048,24)
for nm,fr in(('one shared question pull',B+['sQ','sF']),('plus a part of each version (run)',B+['sQ','sR','sF'])):
    gr=[n for n in fr if n!='sR']; p,se,e=cv(d,fr,groups=gr,ng=2); print(f'  both together, {nm}: error {e.sum()/d.na.sum():.4f} | [with, hidden]',' '.join(f'{k}={np.round(v,2).tolist()}±{se[k]}' for k,v in p.items()),flush=True)
