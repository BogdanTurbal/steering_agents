"""A. Does firmness say who is right? Qwen4 splits with a private re-check and a finished debate."""
import json,collections,numpy as np; rng=np.random.default_rng(0)
A=json.load(open('../laws18_20261231/all.json')); D={(w['q'],tuple(w['H'][0])):w['H'] for w in A['deb'] if w['model']=='Qwen4'}
ci=lambda v:(lambda v:'%+.3f [%+.3f, %+.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float)) if len(v) else '-'
def cr(c,g): m=max(c.values()); return (c.get(g,0)==m)/sum(x==m for x in c.values())
W=[w for w in A['firm'] if len(set(w['l0']))>1 and None not in w['s']]; R=[]
for w in W:
    H=D.get((w['q'],tuple(w['l0'])))
    if not H or None in H[-1] or not(len(H)==6 or len(set(H[-1]))==1): continue
    l,s,g=w['l0'],w['s'],w['g']; v=collections.Counter(l); f=collections.Counter(a for a,b in zip(l,s) if a==b); R.append((cr(v,g),cr(f if f else v,g),cr(collections.Counter(s),g),cr(v+f,g),cr(collections.Counter(H[-1]),g)))
R=np.array(R); print('finished debates',len(R))
for n,j in(('first vote',0),('only firm agents vote',1),('vote of the re-checks',2),('firm votes count double',3),('debate',4)): print('  %-26s right %.3f | minus debate %s'%(n,R[:,j].mean(),ci(R[:,j]-R[:,4])))
x=[];z=collections.defaultdict(list)
for w in W:
    l,s,g=w['l0'],w['s'],w['g']; v=collections.Counter(l); f=collections.Counter(a for a,b in zip(l,s) if a==b)
    if g in v:
        o=[a for a in v if a!=g and v[a]==v[g]]
        if o: x.append(f[g]/v[g]-np.mean([f[a]/v[a] for a in o]))
    if sorted(v.values())==[1,3]:
        a=max(v,key=v.get); b=min(v,key=v.get); z[('lone firm' if f[b] else 'lone wavers',f'{f[a]} of 3 firm')].append((b==g,a==g))
print('same number of votes: right answer firmer than wrong by',ci(x)); print('3 against 1:')
for k,t in sorted(z.items()): print('  ',k,'n=%d lone right %.2f, majority right %.2f'%(len(t),*np.mean(t,0)))
