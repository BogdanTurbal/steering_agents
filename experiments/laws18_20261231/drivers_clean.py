"""What sets the pull inside a protocol? Final answer among the first answers ~ softmax of: first votes, named by agent 1, named by agent 4, letter position (0-1), popularity in other samples of the same model, right answer.
Same first votes for all protocols (Qwen3.8, 185 splits). Exploratory; 6 effects x 11 protocols, so single intervals just above 0 mean little."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('onepull.py').read())
from scipy.optimize import minimize
sc={}
for l in open(glob.glob(R+'sc20_vote_confirm200x2_2*')[0]+'/panel/decisions.jsonl'):
    r=json.loads(l); sc.setdefault(r['id'],[]).extend(x for a,x in r['labels'].items() if x and a not in('a1','a2','a3','a4'))
N=['votes','agent 1','agent 4','letter','popularity','right']; Z=np.zeros((len(S),4,6)); M=np.zeros((len(S),4))
for z,k in enumerate(S):
    O=sorted(set(f0[k])); c=collections.Counter(sc.get(k.split('#')[0],[])); t=sum(c.values())
    for j,o in enumerate(O): Z[z,j]=[f0[k].count(o),f0[k][0]==o,f0[k][3]==o,(ord(o)-65)/9,np.log((c[o]+.5)/(t+5)),o==gold[k]]; M[z,j]=1
def fit(y,i):
    i=i[y[i]>=0]; X,m,t=Z[i],M[i],y[i]
    def f(p): u=np.where(m>0,X@p,-1e9); u=u-u.max(1,keepdims=True); e=np.exp(u); s=e.sum(1); P=e/s[:,None]; r=np.arange(len(i)); return -(u[r,t]-np.log(s)).mean()+.005*p@p,-(X[r,t]-(P[...,None]*X).sum(1)).mean(0)+.01*p
    return minimize(f,np.zeros(6),jac=True,method='BFGS').x
rows=[np.where(ix==a)[0] for a in range(len(u))]; print('questions with other samples:',sum(q_ in sc for q_ in u),'of',len(u)); al=np.arange(len(S)); T=[]
for n in F:
    y=np.array([sorted(set(f0[k])).index(F[n][k]) if F[n][k] in f0[k] else -1 for k in S]); p=fit(y,al); B=np.array([fit(y,np.concatenate([rows[a] for a in rng.integers(0,len(u),len(u))])) for _ in range(200)]); T.append(p)
    print(f'{n:20s} n={(y>=0).sum()} '+' | '.join('%s %+.2f [%+.2f, %+.2f]'%(N[j],p[j],*np.percentile(B[:,j],[2.5,97.5])) for j in range(6)),flush=True)
print('average over the ten protocols',dict(zip(N,np.mean(T[1:],0).round(2).tolist())))
