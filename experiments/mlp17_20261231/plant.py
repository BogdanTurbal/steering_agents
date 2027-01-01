"""Positive control for train.py: add a known clue (STRENGTH sd along the 5th main text direction) to the first-answer text of agents who are right. A working network must find it.
python plant.py STRENGTH"""
import sys,numpy as np,train as t
s=float(sys.argv[1]); Z=t.C0.reshape(-1,t.C0.shape[2]); c=np.linalg.eigh(np.cov(Z.T))[1][:,-5].astype(np.float32); sd=(Z@c).std()
R=np.array([[l==w['g'] for l in w['l0']] for w in t.S],np.float32); t.C0+=(s*sd*R)[...,None]*c; t.C0-=t.C0.mean(1,keepdims=True); t.SH=True   # SH only skips the pretrained branch here
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    f=t.C0@c; p=[(f[a,i]>f[a,j]) for a in range(t.n) for i in range(4) for j in range(4) if R[a,i]>R[a,j]]; Q={k:np.zeros(t.n) for k in('votes','linear','mlp')}; wd=[]
    with ProcessPoolExecutor(2) as ex:
        for te,r in ex.map(t.one,range(10)):
            wd.append((r['linear_wd'],r['mlp_wd']))
            for k in Q: Q[k][te]=t.credit(r[k],t.Y[te],t.M[te])
    I=np.random.default_rng(0).integers(0,t.n,(10000,t.n)); print(f'planted {s} sd: clue alone ranks right above wrong in {np.mean(p):.3f} of pairs | penalties {wd}')
    for k,v in Q.items(): e=v-Q['votes']; print(f'  {k:7s} right {v.mean():.3f} | minus votes {e.mean():+.3f} [%+.3f, %+.3f]'%tuple(np.percentile(e[I].mean(1),[2.5,97.5])))
