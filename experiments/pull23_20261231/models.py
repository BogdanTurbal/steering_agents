"""Do Qwen4 and Qwen3.8 share the pull of a question? pull = shared part sQ + part of the model sR (block = question x model) + round part. Then: is the right answer favoured more when both agree?"""
from pm import *
D3,G=load('Qwen3.8'); D4,_=load('Qwen4'); both={w['q'] for w in D3}&{w['q'] for w in D4}
D=[{**w,'grp':0,'blk':w['q']+'|3'} for w in D3 if w['q'] in both]+[{**w,'grp':1,'blk':w['q']+'|4'} for w in D4 if w['q'] in both]
nx=[1 for q in both if len({x for w in D3 if w['q']==q for x in w['H'][0]}&{x for w in D4 if w['q']==q for x in w['H'][0]})>1]
print(len(both),'questions split in both models,',len(nx),'share at least two answers;',len(D),'debates')
B=['k1','c1','k2','c2']; gr=B; d=Data(D,G); d.draws(1024,16); R={}
for n,x in(('own pull for each model',['sR']),('one pull for both',['sQ']),('shared part + own part',['sQ','sR'])): 
    p,s,e=cv(d,B+['tau','sF']+x,groups=gr,ng=2); R[n]=e; print(f'  {n:26s} error {e.sum()/d.na.sum():.4f} better than separate {cmp(d,R["own pull for each model"],e)} |',' '.join(f'{k} {p[k]:.2f}±{s[k]:.2f}' for k in['tau','sF']+x),flush=True)
print('  share of the pull common to both models: %.2f'%(p['sQ']**2/(p['sQ']**2+p['sR']**2)))
r=np.random.default_rng(0); b=[]
for _ in range(60): z=fit(d,B+['tau','sF','sQ','sR'],w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,groups=gr,ng=2,it=12); b.append(z['sQ']**2/(z['sQ']**2+z['sR']**2+1e-9))
print('  range [%.2f, %.2f]'%tuple(np.percentile(b,[2.5,97.5])))
# within one model the same measure: split Qwen3.8 repeats of a question into two halves treated as two 'models'
c=collections.Counter(); H=[]
for w in D3: c[w['q']]+=1; H.append({**w,'blk':w['q']+'|'+str(c[w['q']]%2)})
H=[w for w in H if c[w['q']]>1]; d=Data(H,G); d.draws(1024,16); p=fit(d,B+['tau','sF','sQ','sR']); print('  control, same model twice: common share %.2f'%(p['sQ']**2/(p['sQ']**2+p['sR']**2)),{k:round(p[k],2) for k in('sQ','sR','sF')})
