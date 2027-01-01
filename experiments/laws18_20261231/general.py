"""Is the movement law the same across tasks, models and group sizes? Next answer ~ softmax(own*k + peers*c), round 1 and later separately."""
import json,glob,gzip,collections,numpy as np; from common import *
RUN='../../results/deltaai/runs/'; S={'medicine, Qwen3.8, 4 agents':['healthcare_vanilla_debate_20261218_005947','healthcare_r5_4agents_20261218_082741'],'medicine, Qwen3.8, 5 agents':['healthcare_r10_int_20261208_150328','healthcare_r5_test_20261208_123106'],'medicine, Qwen3.8, 5 agents, transcript':['healthcare_r10_transcript_20261220_231347'],'medicine, Qwen3.8, 5 agents, thinking shared':['healthcare_r10_shared_thinking_20261218_005530'],'medicine, Qwen4, 5 agents':['healthcare_r10_qwen4_low32k_20261217_150953'],'medicine, Qwen4, 5 agents, transcript':['healthcare_r10_qwen4_transcript_low32k_20261217_150953'],'politics, Qwen3.8, 5 agents':['political_r5_20261209_000756'],'religion, Qwen3.8, 5 agents':['religion_r5_20261209_000756']}
rng=np.random.default_rng(0); out={}
for nm,rs in S.items():
    rows={0:[],1:[]}; n0=sp=0; ag=collections.defaultdict(list)
    for r in rs:
        d=collections.defaultdict(dict)
        for f in glob.glob(RUN+r+'/panel/records*.gz'):
            for l in gzip.open(f,'rt'):
                x=json.loads(l)
                if x['agent'][0]=='a' and x['agent'][1:].isdigit() and x['phase'].split(':')[0] in('initial','rev'): d[x['run']][(x['t']-1,x['agent'])]=(x.get('parsed') or {}).get('label')
        for q,v in d.items():
            As=sorted({a for _,a in v}); T=max(t for t,_ in v); H=[[v.get((t,a)) for a in As] for t in range(T+1)]; n0+=1
            if None in H[0]: continue
            if len(set(H[0]))>1: sp+=1
            for t in range(T):
                a,b=H[t],H[t+1]
                if None in a or len(set(a))==1: continue
                O=sorted(set(a)); 
                for i in range(len(As)):
                    if b[i] in O: rows[int(t>0)].append((q.split('#')[0],[[float(a[i]==o),sum(a[j]==o for j in range(len(As)) if j!=i)] for o in O],O.index(b[i])))
    txt=[]
    for k in(0,1):
        R=rows[k]
        if len(R)<60: txt.append(f'only {len(R)} choices'); continue
        X=np.zeros((len(R),6,2)); y=np.zeros((len(R),6)); m=np.zeros((len(R),6))
        for z,(q,f,j) in enumerate(R): X[z,:len(f)]=f; y[z,j]=1; m[z,:len(f)]=1
        d_=dict(X=X,y=y,m=m); q=np.array([z[0] for z in R]); s=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]; p=fit(s,[1.,1.],d_,np.arange(len(R)),l2=1e-3,tries=1); u=np.unique(q); ix={z:np.where(q==z)[0] for z in u}; b=np.array([fit(s,p,d_,np.concatenate([ix[z] for z in rng.choice(u,len(u))]),l2=1e-3,tries=1) for _ in range(60)]); txt.append('own %.2f [%.2f, %.2f] peer %.2f [%.2f, %.2f] (n=%d, %d q)'%(p[0],*np.percentile(b[:,0],[2.5,97.5]),p[1],*np.percentile(b[:,1],[2.5,97.5]),len(R),len(u)))
    print(f'{nm:46s} splits {sp}/{n0}\n     round 1: {txt[0]}\n     later:   {txt[1]}',flush=True)
