"""Is the pull a property of the question or of one run? Debate run twice per question with different first votes: agreement of the final answers, measured vs simulated with the pull shared by both runs or redrawn."""
import contextlib,io
src=open('q3.py').read().split("print(f'\\nA.")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
Rn=collections.defaultdict(list)
for q,H in W: Rn[q].append(H)
pr=[(q,a,b) for q in Rn for a,b in itertools.combinations(Rn[q],2) if len(set(a[0]))>1 and len(set(b[0]))>1]; Q=[x[0] for x in pr]; top=lambda H:max(AZ,key=lambda o:(cnt(H[5])[AZ.index(o)],cnt(H[0])[AZ.index(o)])); m=np.array([top(a)==top(b) for _,a,b in pr],float)
def go(h,e,O):
    a=np.array([O.index(x) for x in h]); a=np.tile(a,(len(e),1)); C0=np.eye(len(O))[a].sum(1)
    for t in range(5): H=np.eye(len(O))[a]; k,c=(1.49,1.42) if t==0 else (.91,1.03); u=k*H+c*(H.sum(1,keepdims=True)-H)+e[:,None]; u=np.where((C0>0)[:,None],u,-1e9); a=(u+rng.gumbel(size=u.shape)).argmax(2)
    return (np.eye(len(O))[a].sum(1)+1e-3*C0).argmax(1)
def sim(sh):
    o=[]
    for q,a,b in pr: O=sorted(set(a[0])|set(b[0])); g=np.array([x==G[q] for x in O]); e=lambda:1.46*rng.normal(size=(300,len(O)))+.83*g; e1=e(); e2=e1 if sh else e(); o.append((go(a[0],e1,O)==go(b[0],e2,O)).mean())
    return np.array(o)
A,B=sim(True),sim(False); print(f'{len(pr)} pairs of split debates on {len(set(Q))} questions: same final answer {boot(m,Q)} | simulated, pull belongs to the question {A.mean():.3f} (measured minus this {boot(m-A,Q)}) | redrawn each run {B.mean():.3f} (minus this {boot(m-B,Q)})')
