"""Note 40, no API calls. Shapes of answer distributions."""
import json,collections,numpy as np; from scipy.optimize import minimize; rng=np.random.default_rng(0)
a=json.load(open('../laws18_20261231/all.json')); g=a['gold']; sc=json.load(open('../laws18_20261231/samples.json')); q4={w['q']:sum(x==g[w['q']] for x in w['l']) for w in a['first'] if None not in w['l']}
def shape(v,gold):
    c=collections.Counter(v); n=len(v); o=sorted(c.values(),reverse=True)+[0]; p=np.array(list(c.values()))/n; m=[k for k in c if c[k]==o[0]]
    return dict(n=n,top=o[0]/n,second=o[1]/n,kinds=len(c),kinds10=sum(x/n>=.1 for x in c.values()),ent=float(-(p*np.log2(p)).sum()),right=(gold in m)/len(m),share=c[gold]/n,rank=None if gold not in c else 1+sum(x>c[gold] for x in c.values()))
Z={q:shape(v,g[q]) for q,v in sc.items() if len(v)>=20}; cis=lambda x:(lambda x:'%.2f [%.2f, %.2f]'%(x.mean(),*np.percentile(x[rng.integers(0,len(x),(4000,len(x)))].mean(1),[2.5,97.5])) if len(x) else '-')(np.array(x,float))
def rows(G):
    for n,X in G: print(f"  {n:34s} n={len(X):3d} top share {cis([z['top'] for z in X])} | second {np.mean([z['second'] for z in X]):.2f} | answers given by >=10%: {np.mean([z['kinds10'] for z in X]):.1f} | spread (bits) {np.mean([z['ent'] for z in X]):.2f} | one answer >=90%: {np.mean([z['top']>=.9 for z in X]):.2f} | top answer right {cis([z['right'] for z in X])}")
if __name__=='__main__':
    print('QWEN3.8,',len(Z),'questions, samples',collections.Counter(z['n'] for z in Z.values()).most_common(3)); print(' by difficulty = right answers of 4 Qwen4'); rows([(f'{k} of 4 right',[z for q,z in Z.items() if q4.get(q)==k]) for k in(4,3,2,1,0)])
    V=list(Z.values()); print(' top share -> top answer right'); 
    for lo,hi in((.0,.5),(.5,.7),(.7,.9),(.9,.9999),(.9999,1.1)): X=[z for z in V if lo<=z['top']<hi]; print(f'  {lo:.2f}-{min(hi,1):.2f} n={len(X)} right {cis([z["right"] for z in X])}')
    W=[z for z in V if z['right']==0]; print(' top answer wrong:',len(W),'| right one is second %.2f, lower %.2f, never given %.2f'%(np.mean([z['rank']==2 for z in W]),np.mean([(z['rank'] or 0)>2 for z in W]),np.mean([z['rank'] is None for z in W])))
    C=[z for z in W if z['top']>=.9]; print('  of these sure (>=90%):',len(C),'right never given %.2f'%np.mean([z['rank'] is None for z in C]))
    y=np.array([z['right']>=.5 for z in V],float); fo=rng.permutation(len(V))%10
    def cv(F):
        X=np.array([[1]+[z[f] for f in F] for z in V],float); X[:,1:]=(X[:,1:]-X[:,1:].mean(0))/X[:,1:].std(0) if F else X[:,1:]; p=np.zeros(len(V))
        for h in range(10):
            t=fo!=h; w=minimize(lambda w:np.logaddexp(0,-(2*y[t]-1)*(X[t]@w)).mean()+.005*w[1:]@w[1:],np.zeros(X.shape[1])).x; p[~t]=X[~t]@w
        r=p[y==1][:,None]-p[y==0]; return np.logaddexp(0,-(2*y-1)*p),((r>0)+.5*(r==0)).mean()
    base=cv([]); T=cv(['top']); print(' telling right from wrong top answers, unseen questions (error lower is better; AUC .5 = coin)')
    for n,F in(('nothing',[]),('top share',['top']),('top + second + spread + kinds',['top','second','ent','kinds'])): l,u=cv(F); d=T[0]-l; print(f'  {n:32s} error {l.mean():.3f} AUC {u:.3f} | better than top share by {d.mean():+.4f} [{np.percentile(d[rng.integers(0,len(d),(4000,len(d)))].mean(1),2.5):+.4f}, {np.percentile(d[rng.integers(0,len(d),(4000,len(d)))].mean(1),97.5):+.4f}]')
    import os
    if os.path.exists('gemma40.jsonl'):
        mg={j['id']:j['gold'] for j in map(json.loads,open('../family26_20261231/medqa.jsonl'))}; A=collections.defaultdict(list)
        for z in map(json.loads,open('gemma40.jsonl')):
            if z['label']: A[z['key'].split('|')[1]].append(z['label'])
        K={(t,q):shape(A[q],(mg if s=='medqa' else g)[q]) for s,t,q in json.load(open('items.json')) if A[q]}; print('GEMMA, answers per question',min(z['n'] for z in K.values()),'-',max(z['n'] for z in K.values())); rows([(t,[z for (u,_),z in K.items() if u==t]) for t in('ordinary','easy','hard')])
        for t in('ordinary','easy','hard'): X=[z for (u,_),z in K.items() if u==t and z['top']>=.9]; print('  sure (>=90%) in',t,len(X),'right',cis([z['right'] for z in X]))
        for t in('hard',): X=[z for (u,_),z in K.items() if u==t]; print('  hard: right answer never given',np.mean([z['rank'] is None for z in X]),'mean share of the right answer %.2f'%np.mean([z['share'] for z in X]))
