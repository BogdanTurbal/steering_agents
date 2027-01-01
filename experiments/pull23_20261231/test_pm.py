"""Recovery test: plant known pulls on the real first answers, fit all parts, see if they come back."""
import time; from pm import *
D,G=load('Qwen3.8'); print(dev,len(D),'debates; runs per question',np.bincount(np.bincount([sorted({w['q'] for w in D}).index(w['q']) for w in D])))
base=dict(k1=1.5,c1=1.5,k2=1.1,c2=1.3,tau=.5)
for name,s in(('question only',dict(sQ=1.3)),('question + round',dict(sQ=1.,sF=1.)),('run + round',dict(sR=1.,sF=1.)),('question + run + round',dict(sQ=.9,sR=.9,sF=.9))):
    for seed in(1,2):
        t0=time.time(); d=Data(simulate(D,G,{**base,**s},np.random.default_rng(seed)),G); d.draws(512,16); p=fit(d,['k1','c1','k2','c2','tau','sQ','sR','sF']); print(f'{name:24s} planted {s} -> found',{n:p[n] for n in('sQ','sR','sF','k1','c1','k2','c2','tau')},f'{time.time()-t0:.0f}s',flush=True)
