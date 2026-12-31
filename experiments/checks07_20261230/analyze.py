import json,os,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); rng=np.random.default_rng(0); I=json.load(open('items.json')); R={r['key']:r for r in map(json.loads,open('records.jsonl'))}
ci=lambda e:'%+.3f [%+.3f, %+.3f]'%(np.mean(e),*np.percentile(rng.choice(np.array(e,float),(20000,len(e))).mean(1),[2.5,97.5]))
def score(k,u,v,g): p=R[k]['parsed']; return .5 if not p else float({'A':u,'B':v}[p['label']]==g)
for arm in('ultra',):
    X=[]
    for it in I:
        ks=[(f"{arm}|{it['q']}|{u}|{v}",u,v) for u,v in((it['a'],it['b']),(it['b'],it['a']))]
        if any(k not in R for k,_,_ in ks): continue
        s=np.mean([score(*k,it['gold']) for k in ks]); pl=np.mean([.5 if x is None else x==it['gold'] for x in it['plain']]); X.append((s,pl,it['gold']==it['b'],it['src']))
    s,pl=np.array([x[0] for x in X]),np.array([x[1] for x in X]); L=np.array([x[2] for x in X]); O=np.array([x[3]=='old' for x in X]); rs=[r for k,r in R.items() if k.startswith(arm)]
    print(f'{arm}: n={len(X)} right per call {s.mean():.3f} plain {pl.mean():.3f} diff {ci(s-pl)}')
    print(f'   lone right (n={L.sum()}): {s[L].mean():.3f} vs plain {pl[L].mean():.3f} | majority right (n={(~L).sum()}): {s[~L].mean():.3f} vs {pl[~L].mean():.3f} | always majority {(~L).mean():.3f}')
    print(f'   old {np.mean((s-pl)[O]):+.3f} (n={O.sum()}) fresh {np.mean((s-pl)[~O]):+.3f} (n={(~O).sum()}) | both orders agree {np.mean(s!=.5):.2f} | cost ${sum(r["cost"] for r in rs):.4f}, {len(rs)} calls, unreadable {sum(not r["parsed"] for r in rs)}, picks A {np.mean([r["parsed"]["label"]=="A" for r in rs if r["parsed"]]):.2f}, tokens {np.mean([r["out"] for r in rs]):.0f}')
Q=[(it,[{'A':u,'B':v}[R[f"ultra|{it['q']}|{u}|{v}"]['parsed']['label']] for u,v in((it['a'],it['b']),(it['b'],it['a']))]) for it in I if all((R.get(f"ultra|{it['q']}|{u}|{v}") or {}).get('parsed') for u,v in((it['a'],it['b']),(it['b'],it['a'])))]
c=[(p[0]==it['gold'],it['plain'].count(p[0])) for it,p in Q if p[0]==p[1]]
if c: print('both orders agree:',len(c),'right %.3f'%np.mean([x for x,_ in c])); z=[x for x,n in c if n>=5]; print('  and Qwen4 checks side with it (>=5 of 8): n=%d right %.3f'%(len(z),np.mean(z))); z=[x for x,n in c if n<=3]; print('  and Qwen4 checks oppose it (<=3 of 8): n=%d right %.3f'%(len(z),np.mean(z)))
