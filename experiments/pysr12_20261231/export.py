import os,sys,io,contextlib,json
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); os.chdir(HERE+'/../confirm31_20261230'); __file__=os.path.abspath('flip.py'); src=open('flip.py').read().split("print('=====')")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
S_=[dict(q=q,l0=L0[q],s=solo[q][1],h1=hist['debate'][q][1],g=gold[q],debate=float(rows['debate r5 (judge on ties)'][q])) for q in q4]+[dict(q=w['q'],l0=w['l0'],s=w['s'],h1=w['h'][0],g=gold[w['q']],debate=float(w['debate'])) for w in W]
import feat; json.dump(S_,open(HERE+'/search_items.json','w'))
for n,f in(('A',feat.A),('B',feat.B)): X,y,m,q=f(S_); np.savez(f'{HERE}/{n}.npz',X=X,y=y,m=m,q=q); print(n,len(q),'rows',len(set(q)),'questions')
