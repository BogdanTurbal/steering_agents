"""Export round-1 choices (old = search data, fresh = untouched test) with signals available in both sets."""
import os,io,contextlib
src=open(os.path.dirname(os.path.abspath(__file__))+'/flip.py').read().split("print('=====')")[0]; __file__=os.path.abspath(__file__)
with contextlib.redirect_stdout(io.StringIO()): exec(src)
A_='ABCDEFGHIJ'; OLD=[dict(q=q,l0=L0[q],s=solo[q][1],h=hist['debate'][q][1:],hl=hist['labels'][q][1:],ck={o:sum(x==o for x,_ in D[q])/max(1,len(D[q])) for o in A_}) for q in q4]
for w in W: w['ck']={w['b']:w['n']/8,w['a']:1-w['n']/8}
K=6; NM=['own','peers','firm','alone','firmpeers','check']
def exp(S_,key='h'):
    X=[];Y=[];M=[];Q=[];drop=0
    for w in S_:
        for i in range(4):
            own=w['l0'][i]; nx=w[key][0][i]; s=w['s'][i]
            if not nx: continue
            o_=sorted(set(w['l0'])|{nx}|({s} if s else set())); 
            if len(o_)>K: drop+=1; continue
            for o in o_+[None]*(K-len(o_)):
                P=[j for j in range(4) if j!=i and w['l0'][j]==o] if o else []
                X.append([0]*6 if o is None else [o==own,len(P),(o==own)*(s==own),s==o,sum(w['s'][j]==o for j in P),w['ck'].get(o,0)]); Y.append(o is not None and o==nx); M.append(o is not None)
            Q.append(w['q'])
    print('choices',len(Q),'dropped',drop); return dict(X=np.array(X,float),y=np.array(Y,float),m=np.array(M,float),q=np.array(Q))
for nm,d in(('old',exp(OLD)),('old_labels',exp(OLD,'hl')),('fresh',exp(W))): np.savez('../pysr09_20261230/'+nm+'.npz',**d)
