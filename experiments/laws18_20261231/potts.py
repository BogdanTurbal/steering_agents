"""One-number law: next answer ~ softmax(J * votes incl. own). Tests: own = one vote? votes or shares? one J for all? Questions held out."""
import json,glob,gzip,collections,hashlib,numpy as np; from common import *
RUN='../../results/deltaai/runs/'; rng=np.random.default_rng(0); A=json.load(open('all.json')); H5={'Qwen3.8 N=5':['healthcare_r10_int_20261208_150328','healthcare_r5_test_20261208_123106','healthcare_r10_transcript_20261220_231347','healthcare_r10_shared_thinking_20261218_005530'],'Qwen4 N=5':['healthcare_r10_qwen4_low32k_20261217_150953','healthcare_r10_qwen4_transcript_low32k_20261217_150953']}
D={'Qwen4 N=4':[(w['q'],w['H']) for w in A['deb'] if w['model']=='Qwen4'],'Qwen3.8 N=4':[(w['q'],w['H']) for w in A['deb'] if w['model']=='Qwen3.8' and w['plain']]}
for n,rs in H5.items():
    D[n]=[]
    for r in rs:
        d=collections.defaultdict(dict)
        for f in glob.glob(RUN+r+'/panel/records*.gz'):
            for l in gzip.open(f,'rt'):
                x=json.loads(l)
                if x['agent'][0]=='a' and x['agent'][1:].isdigit() and x['phase'].split(':')[0] in('initial','rev'): d[x['run']][(x['t']-1,x['agent'])]=(x.get('parsed') or {}).get('label')
        for q,v in d.items(): D[n].append((q.split('#')[0],[[v.get((t,f'a{i}')) for i in range(1,6)] for t in range(max(t for t,_ in v)+1)]))
def data(L,late):
    R=[]
    for q,H in L:
        for t in range(len(H)-1):
            a,b=H[t],H[t+1]
            if (t>0)!=late or None in a or len(set(a))==1: continue
            O=sorted(set(a)); n=len(a)
            for i in range(n):
                if b[i] in O: R.append((q,[[float(a[i]==o),sum(a[j]==o for j in range(n) if j!=i),n] for o in O],O.index(b[i])))
    X=np.zeros((len(R),6,3)); y=np.zeros((len(R),6)); m=np.zeros((len(R),6))
    for z,(q,f,j) in enumerate(R): X[z,:len(f)]=f; m[z,:len(f)]=1; y[z,j]=1
    return dict(X=X,y=y,m=m,q=np.array([r[0] for r in R]))
one=lambda p,X:p[0]*(X[...,0]+X[...,1]); two=lambda p,X:p[0]*X[...,0]+p[1]*X[...,1]; peer=lambda p,X:p[0]*X[...,1]
tb=lambda p,X:p[0]*X[...,0]+sum(p[k]*(X[...,1]==k) for k in(1,2,3,4)); share=lambda p,X:p[0]*(X[...,0]+X[...,1])/np.maximum(X[...,2],1); alls={}
for late in(False,True):
    print('\n=== '+('later rounds' if late else 'round 1'))
    for n,L in D.items():
        d=data(L,late); alls[n,late]=d; q=d['q']; f=np.array([int(hashlib.md5(z.encode()).hexdigest(),16)%5 for z in q]); E={k:np.zeros(len(q)) for k in('one','two','table')}
        for k in range(5):
            for nm,s,p0 in(('one',one,[1.]),('two',two,[1.,1.]),('table',tb,[1.,1.,2.,3.,4.])): p=fit(s,p0,d,np.where(f!=k)[0],l2=1e-4,tries=1); i=np.where(f==k)[0]; E[nm][i]=nll(s(p,d['X'][i]),d,i)
        pa=fit(two,[1.,1.],d,np.arange(len(q)),tries=1); J=fit(one,[1.],d,np.arange(len(q)),tries=1)[0]; u=np.unique(q); ix={z:np.where(q==z)[0] for z in u}; b=[]
        for _ in range(80): i=np.concatenate([ix[z] for z in rng.choice(u,len(u))]); z=fit(two,pa,d,i,tries=1); b.append((z[0]-z[1],fit(one,[J],d,i,tries=1)[0]))
        b=np.array(b); print(f'{n:12s} n={len(q):4d} J {J:.2f} [{np.percentile(b[:,1],2.5):.2f}, {np.percentile(b[:,1],97.5):.2f}] | own minus one peer {pa[0]-pa[1]:+.2f} [{np.percentile(b[:,0],2.5):+.2f}, {np.percentile(b[:,0],97.5):+.2f}] | held-out error: 1 number {E["one"].mean():.4f}, 2 numbers {E["two"].mean():.4f}, 5-number table {E["table"].mean():.4f} | table gain {boot(E["one"]-E["table"],q)}',flush=True)
print('\nvotes or shares? fit on 4 agents, predict 5 agents (round 1)')
for m in('Qwen3.8','Qwen4'):
    a,b=alls[m+' N=4',False],alls[m+' N=5',False]; e=[]
    for s in(one,share): p=fit(s,[1.],a,np.arange(len(a['q'])),tries=1); e.append(nll(s(p,b['X']),b))
    print(f'  {m}: votes {e[0].mean():.4f}, shares {e[1].mean():.4f} | votes better by {boot(e[1]-e[0],b["q"])}')
