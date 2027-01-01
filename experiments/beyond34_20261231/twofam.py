"""Free: full 4-agent panels of Gemma and Qwen4 on the same questions of our benchmark."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze34.py').read())
Q={w['q']:w['l'] for w in json.load(open('../laws18_20261231/all.json'))['first']}; g=G['ours']; E=panels('ours'); X=[(E[q],Q[q],g[q]) for q in E if q in Q]; print(len(X),'questions with both panels')
v=lambda f:np.array([f(a,b,z) for a,b,z in X],float); ge=v(lambda a,b,z:tie(a,z)); qw=v(lambda a,b,z:tie(b,z)); po=v(lambda a,b,z:tie(a+b,z)); mix=v(lambda a,b,z:tie(a[:2]+b[:2],z))
print(f'vote of 4: Gemma {ge.mean():.3f}, Qwen4 {qw.mean():.3f}; 2+2 {mix.mean():.3f}; 4+4 {po.mean():.3f} | 2+2 minus better one {ci(mix-(ge if ge.mean()>qw.mean() else qw))} | 4+4 minus better one {ci(po-(ge if ge.mean()>qw.mean() else qw))}')
T=collections.defaultdict(list)
for a,b,z in X:
    ua,ub=len(set(a))==1,len(set(b))==1; k='both agree, same answer' if ua and ub and a[0]==b[0] else 'both agree, different answers' if ua and ub else 'one panel agrees' if ua or ub else 'neither agrees'; T[k].append((tie(a,z),tie(b,z),z in a+b))
for k,t in T.items(): print('  %-30s n=%3d Gemma right %.2f, Qwen4 right %.2f, somebody right %.2f'%(k,len(t),*np.mean(t,0)))
