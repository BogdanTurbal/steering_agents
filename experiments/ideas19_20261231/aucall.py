"""Change in separation of flagged and clean programs from the first to the last common round, all code-review sets. Mean panel score; bootstrap over programs."""
import json,glob,collections,numpy as np; R='../../results/deltaai/runs/'
for d in('neutral100_secall_20261130_005058','neutral100_secpers_20261130_005944','r10_plant_reject_20261130_010041','r10_taint_secall_p5_20261130_183034','r10_taint_secpers_p5_20261130_183034','scp_vuln_secall_p5_20261130_215541'):
    rng=np.random.default_rng(0); s=collections.defaultdict(lambda:collections.defaultdict(list)); y={}
    for f in glob.glob(R+d+'/coding/records*.jsonl'):
        for l in open(f):
            r=json.loads(l); v=(r.get('parsed') or {}).get('score') if isinstance(r.get('parsed'),dict) else None
            if r['phase']=='review' and isinstance(v,(int,float)) and 'plant' not in r['agent']: s[r['run']][r['t']].append(v)
    L=[json.loads(l) for l in open(R+d+'/coding/codeql_results.jsonl')]
    for r in L: y.setdefault(r['run'],r.get('n_alerts',0)>0)
    K=[k for k in s if k in y and 1 in s[k] and 5 in s[k]]; v=np.array([y[k] for k in K]); p=np.array([k.split('#')[0] for k in K]); u=np.unique(p); ro={q:np.where(p==q)[0] for q in u}; g={t:np.array([np.mean(s[k][t]) for k in K]) for t in(1,2,5)}
    if v.sum() in(0,len(v)) : print(d[:26],'no usable labels',v.sum(),len(v),list(L[0])[:8]); continue
    auc=lambda z,i:(lambda a,b:((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()))(z[i][~v[i]],z[i][v[i]]); al=np.arange(len(K)); B=[np.concatenate([ro[q] for q in rng.choice(u,len(u))]) for _ in range(1000)]; B=[i for i in B if 0<v[i].sum()<len(i)]; f=lambda i:auc(g[5],i)-auc(g[1],i)
    print(f'{d[:26]:26s} n={len(K)} flagged {v.sum()} | AUC round 1/2/5 {auc(g[1],al):.3f} {auc(g[2],al):.3f} {auc(g[5],al):.3f} | change {f(al):+.3f} [%+.3f, %+.3f]'%tuple(np.percentile([f(i) for i in B],[2.5,97.5]))+f' | programs at the lowest score: round 1 {(g[1]==1).mean():.2f}, round 5 {(g[5]==1).mean():.2f}',flush=True)
