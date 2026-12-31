import json,collections,math,os,io,contextlib
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../split155_20261230'))
src=open('model_v3.py').read().split("# plain rates")[0].split("for a in('debate','labels'):\n    Z,M,y,Q=rowsB(a); fo")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
oldZ={a:rowsB(a) for a in('debate','labels')}; oldmt=mt
N=load('../confirm31_20261230/records.jsonl'); ids=json.load(open('../confirm31_20261230/ids.json')); lb=lambda k:(N[k]['parsed'] or {}).get('label') if k in N else None
rec=[]
for q in ids:
    l0=[lb(f'r0|{q}|a{i}') for i in range(1,5)]
    if None in l0: continue
    c=collections.Counter(l0).most_common(); rec.append((q,l0,c))
print('round 0 complete',len(rec),'agent acc %.3f'%np.mean([x==gold[q] for q,l,_ in rec for x in l]),'splits',collections.Counter(tuple(n for _,n in c) for _,_,c in rec))
W=[];need=lambda q:[f'{q}#t0|{t}|rev:debate|a{i}' for t in range(2,7) for i in range(1,5)]+[f'{q}#t0|2|rev:solo|a{i}' for i in range(1,5)]
for q,l0,c in rec:
    if [n for _,n in c]!=[3,1]: continue
    a,b=c[0][0],c[1][0]; ks=[f'duel|{q}|{u}|{v}|{k}' for u,v in((a,b),(b,a)) for k in range(4)]
    if any(k not in N for k in ks+need(q)): continue
    n=sum((lb(f'duel|{q}|{u}|{v}|{k}')=={u:'A',v:'B'}[b]) for u,v in((a,b),(b,a)) for k in range(4)); h=[[lb(f'{q}#t0|{t}|rev:debate|a{i}') for i in range(1,5)] for t in range(2,7)]
    fd=lead(h[4]) or lb(f'{q}#t0|6|orch:debate|orchestrator'); W.append(dict(q=q,l0=l0,a=a,b=b,n=n,h=h,s=[lb(f'{q}#t0|2|rev:solo|a{i}') for i in range(1,5)],vote=a==gold[q],debate=fd==gold[q],check=(b if n>=5 else a)==gold[q],lone=b==gold[q],d1=credit(h[0],gold[q])))
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(rng.choice(np.array(e,float),(20000,len(e))).mean(1),[2.5,97.5])); g=lambda k:np.array([w[k] for w in W],float)
print('complete 3-1 splits',len(W),'| majority right %.3f lone right %.3f neither %.3f'%(g('vote').mean(),g('lone').mean(),1-g('vote').mean()-g('lone').mean()))
print('vote %.3f debate %.3f check %.3f'%(g('vote').mean(),g('debate').mean(),g('check').mean())); print('MAIN check-debate',ci(g('check')-g('debate')),'better',int((g('check')>g('debate')).sum()),'worse',int((g('check')<g('debate')).sum())); print('check-vote',ci(g('check')-g('vote')),'debate-vote',ci(g('debate')-g('vote')))
for k in('debate','check'): print(k,'rescues lone right %.2f (n=%d), loses majority right %.2f (n=%d)'%(np.mean([w[k] for w in W if w['lone']]),g('lone').sum(),np.mean([1-w[k] for w in W if w['vote']]),g('vote').sum()))
print('share of 8 checks for the lone answer: when lone right %.2f, majority right %.2f, neither %.2f'%tuple(np.mean([w['n']/8 for w in W if f(w)]) for f in(lambda w:w['lone'],lambda w:w['vote'],lambda w:not w['lone'] and not w['vote'])))
print('by threshold (exploratory): ',{t:round(np.mean([(w['b'] if w['n']>=t else w['a'])==gold[w['q']] for w in W]),3) for t in range(3,9)})
# firmness, frozen coefficients from the old split questions; own knowledge unavailable here -> dropped from both models
r=collections.defaultdict(list)
for w in W:
    for i in range(4): r[('lone' if w['l0'][i]==w['b'] else 'majority','holds alone' if w['s'][i]==w['l0'][i] else 'wavers')].append(w['h'][0][i]==w['l0'][i])
print('keeps answer in debate round 1:',{k:(round(float(np.mean(v)),2),len(v)) for k,v in sorted(r.items())})
def data(W):
    X=[];y=[];Q=[]
    for w in W:
        for i in range(4):
            own=w['l0'][i]; p=[w['l0'][j] for j in range(4) if j!=i]; nx=w['h'][0][i]; s=w['s'][i]
            if not nx: continue
            o_=sorted(set(w['l0'])|{nx}|({s} if s else set())); X.append(np.array([[o==own,*(p.count(o)==m for m in(1,2,3)),(o==own)*(s==own),(o==s)*(s!=own)] for o in o_],float)); y.append(o_.index(nx)); Q.append(w['q'])
    mx=max(map(len,X)); Z=np.zeros((len(X),mx,6)); M=np.full((len(X),mx),-1e9)
    for i,x in enumerate(X): Z[i,:len(x)]=x; M[i,:len(x)]=0
    return Z,M,np.array(y),np.array(Q)
O=[dict(q=q,l0=L0[q],h=hist['debate'][q][1:],s=solo[q][1]) for q in q4]; Zo,Mo,yo,_=data(O); Zn,Mn,yn,Qn=data(W); uq,inv=np.unique(Qn,return_inverse=True); L={}
for nm,c in(('same firmness',[0,1,2,3]),('own firmness',[0,1,2,3,4,5])): b=fitc(Zo[:,:,c],Mo,yo); L[nm]=np.bincount(inv,-ll(b,Zn[:,:,c],Mn,yn)[0])/4; print(nm,'log-loss on fresh data %.3f'%L[nm].mean())
print('FIRMNESS gain',ci(L['same firmness']-L['own firmness']))
z=[np.mean([w['s'][i]==w['l0'][i] for i in range(4) if w['l0'][i]==gold[w['q']]])-np.mean([w['s'][i]==w['l0'][i] for i in range(4) if w['l0'][i]!=gold[w['q']]]) for w in W if w['lone'] or w['vote']]; print('right agents hold alone more often by',ci(z),len(z))
print('cost $%.3f'%sum(r['cost'] for r in N.values()))
