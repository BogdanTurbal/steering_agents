import numpy as np, collections
K=6; NA=['own','peers','firm','alone','firmpeers','rival','movers']; NB=['votes','firm','revotes','rivalvotes','rivalfirm']
def firmsup(w): return collections.Counter(a for a,s in zip(w['l0'],w['s']) if a==s)
def A(S):
    X=[];Y=[];M=[];Q=[]
    for w in S:
        fs=firmsup(w)
        for i in range(4):
            nx=w['h1'][i]; s=w['s'][i]
            if not nx: continue
            O=sorted(set(w['l0'])|{nx}|({s} if s else set()))
            if len(O)>K: continue
            for o in O+[None]*(K-len(O)):
                J=[j for j in range(4) if j!=i]; own=o==w['l0'][i]
                X.append([0]*7 if o is None else [own,sum(w['l0'][j]==o for j in J),own and s==o,s==o,sum(w['l0'][j]==o==w['s'][j] for j in J),max([fs[p] for p in O if p!=o] or [0]),sum(w['s'][j]==o!=w['l0'][j] for j in J)]); Y.append(o is not None and o==nx); M.append(o is not None)
            Q.append(w['q'])
    return np.array(X,float),np.array(Y,float),np.array(M,float),np.array(Q)
def B(S,all_=False):
    X=[];Y=[];M=[];Q=[]
    for w in S:
        O=sorted(set(w['l0'])|{x for x in w['s'] if x}); fs=firmsup(w); v=collections.Counter(w['l0']); r=collections.Counter(w['s'])
        if len(O)>K or(not all_ and w['g'] not in O): continue
        for o in O+[None]*(K-len(O)): X.append([0]*5 if o is None else [v[o],fs[o],r[o],max([v[p] for p in O if p!=o] or [0]),max([fs[p] for p in O if p!=o] or [0])]); Y.append(o==w['g'] and o is not None); M.append(o is not None)
        Q.append(w['q'])
    return np.array(X,float),np.array(Y,float),np.array(M,float),np.array(Q)
