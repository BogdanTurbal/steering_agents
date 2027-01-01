"""Free follow-up. 1) Firm lone agent against 3 with a waverer: Qwen4 (where the pattern was found) and Gemma (new). Where does the waverer go? 2) Rules that act on it, on all splits. 3) Look-up as a reason to switch."""
import contextlib,io
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze34.py').read())
Z=[]; A_=json.load(open('../laws18_20261231/all.json')); D={(w['q'],tuple(w['H'][0])):w['H'] for w in A_['deb'] if w['model']=='Qwen4'}
for w in A_['firm']:
    H=D.get((w['q'],tuple(w['l0'])))
    if len(set(w['l0']))>1 and None not in w['s'] and H and None not in H[-1] and (len(H)==6 or len(set(H[-1]))==1): Z.append(('Qwen4',w['l0'],w['s'],H[-1],w['g']))
for s in('medqa','ours'):
    N=R0[s]
    for q,l in panels(s).items():
        c=[RE.get(f'{s}|{q}|a{i}') for i in range(1,5)]
        if len(set(l))>1 and None not in c:
            P=path(lambda t,i:N.get(f'{q}|{t}|a{i}'),l)
            if P: Z.append(('Gemma '+s,l,c,P[-1],G[s][q]))
def info(l,c):
    v=collections.Counter(l)
    if sorted(v.values())!=[1,3]: return None
    a=max(v,key=v.get); b=min(v,key=v.get); mv=[y for x,y in zip(l,c) if x==a and y!=a]; return a,b,c[l.index(b)]==b,mv
print('1) three against one, by what the re-check does')
T=collections.defaultdict(list)
for n,l,c,h,g in Z:
    i=info(l,c)
    if not i: continue
    a,b,fb,mv=i; k='lone firm, 3 firm' if fb and not mv else 'lone firm, a waverer joins the lone answer' if fb and b in mv else 'lone firm, waverer goes elsewhere' if fb else 'lone wavers'
    for m in(n.split()[0],'both'): T[k,m].append((b==g,a==g,tie(h,g)))
for k,t in sorted(T.items()): t=np.array(t,float); print('  %-46s %-6s n=%3d lone right %.2f majority right %.2f debate %.2f | lone minus debate %s'%(*k,len(t),*t.mean(0),ci(t[:,0]-t[:,2])))
print('2) rules on all splits, minus debate')
def rule(l,c,h,g,kind):
    i=info(l,c); d=tie(h,g)
    if not i or not i[2]: return d
    a,b,_,mv=i
    if (kind=='any waverer' and mv) or (kind=='joins the lone answer' and b in mv): return float(b==g)
    return d
for kind in('any waverer','joins the lone answer'):
    for m in('Qwen4','Gemma',''): X=[(rule(l,c,h,g,kind),tie(h,g)) for n,l,c,h,g in Z if n.startswith(m)]; X=np.array(X); print(f'  {kind:24s} {m or "both":6s} {X[:,1].mean():.3f} -> {X[:,0].mean():.3f} | {ci(X[:,0]-X[:,1])}')
print('3) agreed panel, both answers with related passages name the same other answer')
for s in('medqa','ours'):
    for ok in(False,True):
        e=[]
        for x in I:
            if x['s']==s and (x['panel']==x['gold'])==ok: a=[[L.get(f'{r}|{s}|{x["q"]}|{n}') for n in(0,1)] for r in('related','unrelated')]; e.append([z[0]==z[1]!=x['panel'] for z in a]+[z[0]==z[1]==x['gold']!=x['panel'] for z in a])
        e=np.array(e,float); print(f'  {s} panel {"right" if ok else "wrong"} n={len(e)}: switches {e[:,0].mean():.3f} (unrelated {e[:,1].mean():.3f}), to the right answer {e[:,2].mean():.3f} ({e[:,3].mean():.3f})')
