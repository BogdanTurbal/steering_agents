"""Note 32: debate gain on ordinary questions. New questions alone first, then together with the first 300. usage: gain32.py [--old] (--old: only the old file, a test of this script)"""
import sys,contextlib,io,collections; sys.path.insert(0,'../pull23_20261231')
with contextlib.redirect_stdout(io.StringIO()): exec(open('wall2.py').read())
def full(f):
    N={}
    for l in open(f):
        r=json.loads(l)
        if r['parsed']: N[r['key']]=r['parsed']['label']
    return N
def part(n,fs,G):
    N={}; [N.update(full(f)) for f in fs]; Q=sorted({k.split('|')[1] for k in N if k.startswith('r0|')}); rows=[]
    for q in Q:
        h=[N.get(f'r0|{q}|a{i}') for i in range(1,5)]
        if None in h: continue
        H=[h]
        for t in range(2,7):
            if len(set(H[-1]))==1: break
            x=[N.get(f'{q}|{t}|a{i}') for i in range(1,5)]
            if None in x: break
            H.append(x)
        rows.append((q,H,len(set(H[-1]))==1 or len(H)==6))
    V=np.array([tie(H[0],G[q]) for q,H,_ in rows]); E=np.array([tie(H[-1],G[q]) for q,H,_ in rows]); one=np.array([np.mean([x==G[q] for x in H[0]]) for q,H,_ in rows]); sp=np.array([len(set(H[0]))>1 for _,H,_ in rows]); fin=np.array([f for *_,f in rows]); has=np.array([G[q] in H[0] for q,H,_ in rows]); s=sp&fin
    print(f'\n== {n}: {len(Q)} questions, {len(rows)} with 4 answers, {sp.sum()} splits, {(sp&~fin).sum()} debates broken off')
    print(f'one answer {ci(one)} | vote minus one {ci(V-one)}\nall 4 agree: {(~sp).mean():.3f} of questions, right {ci(E[~sp])}')
    print(f'splits: vote {ci(V[s])} -> debate {ci(E[s])}; GAIN {ci((E-V)[s])} (n={s.sum()})\n  broken-off ones counted by last full round: gain {ci((E-V)[sp])} (n={sp.sum()})\n  right answer proposed: gain {ci((E-V)[s&has])} (n={(s&has).sum()}, {has[sp].mean():.2f} of splits)')
    print(f'all questions: vote {ci(V)}; rule "debate only splits" {ci(E)}; gain {ci(E-V)}')
    D=[dict(q=q,H=H) for (q,H,f),z in zip(rows,s) if z]
    for sh in((3,1),(2,2),(2,1,1),(1,1,1,1)):
        X=[w for w in D if tuple(sorted(collections.Counter(w['H'][0]).values(),reverse=True))==sh]
        if X: d=[tie(w['H'][-1],G[w['q']])-tie(w['H'][0],G[w['q']]) for w in X]; print('  shape','-'.join(map(str,sh)),f'n={len(X)} gain {ci(d)}')
    a=[tie(w['H'][-1],G[w['q']]) for w in D if max(collections.Counter(w['H'][0]).values())==3 and w['H'][0].count(G[w['q']])==1]; b=[1-tie(w['H'][-1],G[w['q']]) for w in D if w['H'][0].count(G[w['q']])==3]; z=[1-tie(w['H'][-1],G[w['q']])for w in D if w['H'][0].count(G[w['q']])==3]
    print(f'  lone right agent wins {ci(a)} (n={len(a)}); right majority of 3 loses {ci(b)} (n={len(b)})')
    print(f'  ends unanimous {np.mean([len(set(w["H"][-1]))==1 for w in D]):.2f}, rounds {np.mean([len(w["H"])-1 for w in D]):.2f}, momentum {momentum(D,G):.2f}'); return D
def law(n,D,G):
    d=Data(D,G); d.draws(1024,8); p=fit(d,B); r=np.random.default_rng(0); b=[fit(d,B,w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,it=10) for _ in range(60)]
    print(f'  formula, {n}: '+' | '.join('%s %.2f [%.2f, %.2f]'%(k,p[k],*np.percentile([z[k] for z in b],[2.5,97.5])) for k in B),flush=True); return p['tau'],np.array([z['tau'] for z in b])
if __name__=='__main__':
    O='gemma_medqa.jsonl'; Nw='gemma_medqa2.jsonl'
    S=[('old 300',[O])] if '--old' in sys.argv else [('NEW questions only',[Nw]),('new + first 300',[Nw,O])]
    R=[(n,law(n,part(n,f,GM),GM)) for n,f in S]; mx=sets['our benchmark']
    for n,(t,b) in R: print('push, %s minus our benchmark: %+.2f [%+.2f, %+.2f]'%(n,t-mx[1],*np.percentile(b-np.array(mx[0]),[2.5,97.5])))
