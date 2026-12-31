import io,contextlib
src=open('model_v3.py').read().split("B0=[0,1,2,3,4]")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
def fl(X,y):
    f=lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()+.05*b@b; return minimize(f,np.zeros(X.shape[1])).x
feat={'votes':lambda q,u,v:L0[q].count(u)-L0[q].count(v)}
firm=lambda q,o:sum(L0[q][i]==o and solo[q][1][i]==o for i in range(4)); s1=lambda q,o:solo[q][1].count(o)
feat['firm']=lambda q,u,v:firm(q,u)-firm(q,v); feat['alone']=lambda q,u,v:s1(q,u)-s1(q,v)
for a in('debate','labels'):
    R=[(q,*top(q)) for q in q4 if fin(a,q) in pair[q]]; y=np.array([fin(a,q)==u for q,u,v in R],float); fo=np.array([fold[r[0]] for r in R])
    for S_ in(['votes'],['votes','firm'],['votes','alone']):
        X=np.array([[feat[s](*r) for s in S_] for r in R],float); p=np.zeros(len(y))
        for f in range(10): b=fl(X[fo!=f],y[fo!=f]); p[fo==f]=1/(1+np.exp(-X[fo==f]@b))
        e0=(p-y)**2 if S_==['votes'] else e0; e=e0-(p-y)**2; print(a,'+'.join(S_),'Brier %.3f gain %+.3f [%+.3f, %+.3f]'%(((p-y)**2).mean(),e.mean(),*np.percentile(rng.choice(e,(5000,len(e))).mean(1),[2.5,97.5])))
r={'only firm agents vote':{q:credit([x for x,s in zip(L0[q],solo[q][1]) if x==s] or L0[q],gold[q]) for q in q4},'firm votes count double':{q:credit(L0[q]+[x for x,s in zip(L0[q],solo[q][1]) if x==s],gold[q]) for q in q4}}
for k,x in r.items(): print(k,'%.4f'%((U.sum()+sum(x.values())*155/len(x))/400),'vs vote',cmp(x,base),'vs debate',cmp(x,rows['debate r5 (judge on ties)']))
