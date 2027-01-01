from pm import *
B=['k1','c1','k2','c2','tau']; r=lambda p:{n:round(v,2) if not isinstance(v,list) else np.round(v,2).tolist() for n,v in p.items()}
for M in('Qwen3.8','Qwen4'):
    D,G=load(M); d=Data(D,G); d.draws(1024,16,agent=True); V={'question':['sQ'],'question+round':['sQ','sF'],'run+round':['sR','sF'],'question+run':['sQ','sR'],'question+run+round':['sQ','sR','sF'],'question+round+agent':['sQ','sF','sA']}
    if M=='Qwen4': V={k:v for k,v in V.items() if 'sR' not in v}
    print(f'\n{M}: {len(D)} debates, {d.nq} questions, {int(d.na.sum())} answers; real momentum',momentum(D,G,40),flush=True); e0=None
    for n,x in V.items():
        p,se,e=cv(d,B+x); e0=e if e0 is None else e0; er=e if n=='question+round' else None; m=np.mean([momentum(simulate(D,G,p,np.random.default_rng(s),reps=4),G) for s in(0,1)])
        print(f'{n:24s} error {e.sum()/d.na.sum():.4f} | better than question-only {cmp(d,e0,e)} | momentum {m:.2f} |',' '.join(f'{k}={v:.2f}±{se[k]:.2f}' for k,v in p.items()),flush=True)
