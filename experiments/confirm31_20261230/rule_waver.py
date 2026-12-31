import os
__file__=os.path.abspath(__file__); src=open(os.path.dirname(__file__)+'/flip.py').read().split("print('=====')")[0]
import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(src)
for w in old: w['debate']=rows['debate r5 (judge on ties)'][w['q']]
R={'majority wavers -> lone':lambda w:hold(w,w['a'])<3,'majority wavers and lone holds -> lone':lambda w:hold(w,w['a'])<3 and hold(w,w['b'])==1}
for nm,S_ in(('old',old),('fresh',W),('both',old+W)):
    v=np.array([w['vote'] for w in S_],float); d=np.array([w['debate'] for w in S_],float); print(nm,len(S_),'vote %.3f debate %.3f'%(v.mean(),d.mean()))
    for k,f in R.items(): x=np.array([w['lone'] if f(w) else w['vote'] for w in S_],float); print('   %-40s %.3f used %d | vs vote %s | vs debate %s'%(k,x.mean(),sum(map(f,S_)),ci(x-v),ci(x-d)))
