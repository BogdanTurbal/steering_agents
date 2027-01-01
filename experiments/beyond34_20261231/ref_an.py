"""Results of the DeepSeek referee test."""
import contextlib,io,glob
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze34.py').read())
Q={w['q']:w['l'] for w in json.load(open('../laws18_20261231/all.json'))['first']}; g=G['ours']; E=panels('ours'); qs=sorted(q for q in E if q in Q); R={}; tr=collections.Counter(); cost=0
for f in glob.glob('paid_referee*.jsonl'):
    for z in map(json.loads,open(f)):
        cost+=z['cost']
        if z['label']: R[z['key']]=z['label']
        else: tr[z['key']]+=1
un=lambda q:len(set(E[q]+Q[q]))==1
print('answers',len(R),'never answered',[k for k in tr if k not in R],'cost %.4f'%cost)
m=lambda v:'%.3f (n=%d)'%(np.mean(v),len(v)) if len(v) else '-'
S={q:R[f'solo|{q}'] for q in qs if f'solo|{q}' in R}; F={q:(E[q][0] if un(q) else R.get(f'ref|{q}')) for q in qs}; F={q:x for q,x in F.items() if x}
B=[q for q in qs if q in S and q in F]; v8=lambda q:tie(E[q]+Q[q],g[q]); q4=lambda q:tie(Q[q],g[q]); s=lambda q:S[q]==g[q]; r=lambda q:F[q]==g[q]
print('ALL, same questions: Qwen4 vote',m([q4(q) for q in B]),'| vote of 8',m([v8(q) for q in B]),'| DeepSeek alone',m([s(q) for q in B]),'| panel+referee',m([r(q) for q in B]))
d=lambda a,b,X:ci([float(a(q))-float(b(q)) for q in X])
print(' referee - vote of 8',d(r,v8,B),'\n referee - Qwen4 vote',d(r,q4,B),'\n solo - vote of 8',d(s,v8,B),'\n referee - solo',d(r,s,B))
U=[q for q in B if un(q)]; print('ALL 8 AGREE',len(U),'panel right',m([v8(q) for q in U]))
for ok in(True,False):
    X=[q for q in U if (E[q][0]==g[q])==ok]; print('  panel','right' if ok else 'wrong',len(X),': DeepSeek same answer as panel',sum(S[q]==E[q][0] for q in X),', answer key',sum(s(q) for q in X),', something else',sum(S[q]not in(E[q][0],g[q]) for q in X))
N=[q for q in B if not un(q)]; H=[q for q in N if g[q] in E[q]+Q[q]]; print('NOT ALL AGREE',len(N),': vote of 8',m([v8(q) for q in N]),'solo',m([s(q) for q in N]),'referee',m([r(q) for q in N]),'somebody right',m([g[q] in E[q]+Q[q] for q in N]),'| referee-vote',d(r,v8,N),'| referee-solo',d(r,s,N))
print('  somebody right:',len(H),'vote of 8',m([v8(q) for q in H]),'solo',m([s(q) for q in H]),'referee',m([r(q) for q in H]),'blind pick',m([1/len(set(E[q]+Q[q])) for q in H]),'| referee-vote',d(r,v8,H))
X=[q for q in N if q not in H]; print('  nobody right:',len(X),'solo',m([s(q) for q in X]))
print('solo = vote of 8 top answer',m([S[q] in [x for x,c in collections.Counter(E[q]+Q[q]).items() if c==max(collections.Counter(E[q]+Q[q]).values())] for q in N]))
print('WORST CASE, unanswered = wrong, all 94: vote of 8',m([v8(q) for q in qs]),'solo',m([S.get(q)==g[q] for q in qs]),'referee',m([F.get(q)==g[q] for q in qs]),'| referee-vote',d(lambda q:F.get(q)==g[q],v8,qs))
AJ=json.load(open('../laws18_20261231/all.json')); DB=collections.defaultdict(list)
for w in AJ['deb']:
    if w['plain'] and w['model']=='Qwen4' and None not in w['H'][-1]: DB[w['q']].append(tie(w['H'][-1],g[w['q']]))
print('models',collections.Counter((w['model'],w['plain']) for w in AJ['deb']))
N0=R0['ours']; GD={}
for q in qs:
    h=E[q]
    for t in range(2,7):
        if len(set(h))==1: break
        n=[N0.get(f'{q}|{t}|a{i}') for i in range(1,5)]
        if None in n: h=None; break
        h=n
    if h: GD[q]=tie(h,g[q])
qd={q:float(np.mean(DB[q])) if q in DB else (q4(q) if len(set(Q[q]))==1 else None) for q in qs}
for n,T in(('Qwen4 debate',qd),('Gemma debate',GD)):
    X=[q for q in B if T.get(q) is not None]; Y=[q for q in X if not un(q)]
    print(f'{n}: same {len(X)} questions: debate {np.mean([T[q] for q in X]):.3f} referee {np.mean([r(q) for q in X]):.3f} solo {np.mean([s(q) for q in X]):.3f} | referee-debate',d(r,lambda q:T[q],X),'| solo-debate',d(s,lambda q:T[q],X),'| only where not all 8 agree, referee-debate',d(r,lambda q:T[q],Y))
for a in('solo','ref'):
    c=[z['cost'] for f in glob.glob('paid_referee*.jsonl') for z in map(json.loads,open(f)) if z['key'].startswith(a)]; print(a,'mean cost $%.5f'%np.mean(c),len(c),'calls')
print('DeepSeek alone agrees with all 8 against the key:',[(q,S[q],g[q]) for q in U if S[q]==E[q][0]!=g[q]])
