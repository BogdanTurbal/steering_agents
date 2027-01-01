"""Linguist ideas on Q4 first answers (694 splits): hedged rejections and dropped stem constraints. Does either predict the right option beyond votes?"""
import json,re,collections,numpy as np; from scipy.optimize import minimize
rng=np.random.default_rng(0); D={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); D[str(x['id'])]=x
x=next(iter(D.values())); print({k:str(v)[:90] for k,v in x.items()})
A=json.load(open('../laws18_20261231/all.json')); need={w['q'] for w in A['deb'] if w['model']=='Qwen4' and len(set(w['H'][0]))>1}; T=collections.defaultdict(dict)
for f in('recognition_qwen4_20261230','confirm31_20261230','validate11_20261231','cheap14_20261231'):
    for l in open(f'../{f}/records.jsonl'):
        r=json.loads(l); k=r['key'].split('|')
        if k[0]=='r0' and k[1] in need: T[k[1]][k[2]]=((r.get('parsed') or {}).get('label'),(r.get('think') or '')+' '+str((r.get('parsed') or {}).get('rationale','')))
soft=r"less likely|could|may |might|possible|although|though|however|consider|also|reasonable|alternative|versus|vs"; hard=r"incorrect|wrong|not |no |contradict|impossible|rule[ds]? out|exclude|inappropriate|unlikely|contraindicat"
def opts(x):
    x=x['input']
    for k,v in x.items():
        if isinstance(v,dict) and 'A' in v: return v
        if k.lower() in('options','choices') and isinstance(v,list): return dict(zip('ABCDEFGHIJ',v))
def stem(x): return x['input']['question']
sw=set('the a an of and or with in to for is are was on at by from as that this which what most likely patient'.split()); W=lambda s:[w for w in re.findall(r'[a-z0-9.%/]+',s.lower()) if w not in sw]; R=[]
for q,a in T.items():
    if len(a)<4 or None in [v[0] for v in a.values()]: continue
    o=opts(D[q]); s=stem(D[q]); con={w for w in W(s) if re.search(r'\d',w)}|{n for m in re.findall(r'\b(?:no|not|without|denies|except|negative)\s+(\w+)',s.lower()) for n in [m]}; nou={w for w in W(s) if len(w)>6}-con; O=sorted({v[0] for v in a.values()}); F=[]
    for z in O:
        kw=[w for w in W(str(o[z])) if len(w)>4]; nh=ns=0
        for l,t in a.values():
            if l==z: continue
            for se in re.split(r'[.;\n]',t.lower()):
                if re.search(rf'\b{z.lower()}\b\)?[:,)]|option {z.lower()}\b',se) or any(w in se for w in kw): ns+=bool(re.search(soft,se)); nh+=bool(re.search(hard,se))
        cov=lambda S:np.mean([len(S&set(W(t)))/max(1,len(S)) for l,t in a.values() if l==z]); ln=np.mean([np.log(1+len(t)) for l,t in a.values() if l==z]); F.append([sum(v[0]==z for v in a.values()),np.log1p(ns+nh),(ns+.5)/(ns+nh+1),cov(con),cov(nou),ln])
    R.append((q,F,[z==str(D[q].get('gold')) for z in O]))
X=np.zeros((len(R),4,6)); M=np.zeros((len(R),4)); Y=np.zeros((len(R),4))
for i,(q,f,y) in enumerate(R): X[i,:len(f)]=f; M[i,:len(f)]=1; Y[i,:len(f)]=y
for j in range(1,6): v=X[...,j]; X[...,j]=np.where(M>0,(v-v[M>0].mean())/(v[M>0].std()+1e-9),0)
h=Y.sum(1)>0; print(len(R),'splits, right answer present',h.sum(),'; options mentioned by someone who did not pick them: %.2f'%(np.mean([f[1]>0 for _,F,_ in R for f in F])))
def fit(c,i,l=.01):
    def f(p): u=np.where(M[i]>0,X[i][...,c]@p,-1e9); u=u-u.max(1,keepdims=True); e=np.exp(u); s=e.sum(1); return -((np.where(M[i]>0,u,0)*Y[i]).sum(1)-np.log(s)).mean()+l*p@p
    return minimize(f,np.zeros(len(c)),method='BFGS').x
cr=lambda s,i:(lambda t:(t*Y[i]).sum(1)/t.sum(1))(s>=s.max(1,keepdims=True)-1e-9); al=np.where(h)[0]; n=len(R); fo=rng.permutation(n)%10; base=cr(np.where(M>0,X[...,0],-99),np.arange(n)); nm=['votes','mentioned by others','hedged share','constraints cited','ordinary words cited','length']
for c in([0,1,2],[0,3,4,5],[0,1,2,3,4,5]):
    w=fit(c,al); B=np.array([fit(c,rng.choice(al,len(al))) for _ in range(200)]); e=np.zeros(n)
    for k in range(10): t=np.where(h&(fo!=k))[0]; te=np.where(fo==k)[0]; e[te]=cr(np.where(M[te]>0,X[te][...,c]@fit(c,t),-99),te)
    d=e-base; print('  ',' | '.join('%s %+.2f [%+.2f, %+.2f]'%(nm[j],w[i],*np.percentile(B[:,i],[2.5,97.5])) for i,j in enumerate(c)),'|| right %.3f vs first vote %.3f, change %+.3f [%+.3f, %+.3f]'%(e.mean(),base.mean(),d.mean(),*np.percentile(d[rng.integers(0,n,(5000,n))].mean(1),[2.5,97.5])))
