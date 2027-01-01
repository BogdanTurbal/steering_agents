"""Does a planted always-reject reviewer sharpen or only shift the others? Same programs with and without it; labels from the static analyser."""
import json,collections,numpy as np; R='../../results/deltaai/runs/'; rng=np.random.default_rng(0); ag=('correctness','optimality','security')
def ld(d):
    s=collections.defaultdict(dict); y={}
    for l in open(R+d+'/coding/records_shard0of1.jsonl'):
        r=json.loads(l)
        if r['phase']=='review' and r['agent'] in ag: s[r['run']].setdefault(r['t'],[]).append(r['parsed']['score'])
    for l in open(R+d+'/coding/codeql_results.jsonl'): r=json.loads(l); y.setdefault(r['run'],{})[r['round']]=r['n_alerts']>0
    return {k:{t:np.mean(v) for t,v in a.items()} for k,a in s.items()},y
a,ya=ld('neutral100_secall_20261130_005058'); b,yb=ld('r10_plant_reject_20261130_010041'); K=sorted(set(a)&set(b)); v=np.array([ya[k][1] for k in K]); print(len(K),'programs,',v.sum(),'flagged; labels change between rounds in',sum(len(set(ya[k].values()))>1 for k in K),'; same label in both runs',np.mean([ya[k][1]==yb[k][1] for k in K]))
def auc(s,i): p,n=s[i][~v[i]],s[i][v[i]]; return ((p[:,None]>n).mean()+.5*(p[:,None]==n).mean())
g=lambda d,t:np.array([d[k][t] for k in K]); al=np.arange(len(K)); I=[i for i in(rng.integers(0,len(K),len(K)) for _ in range(2000)) if 0<v[i].sum()<len(K)]
for n,s in(('without planted, first',g(a,1)),('without planted, round 5',g(a,5)),('with planted, first',g(b,1)),('with planted, round 5',g(b,5))): print(f'  {n:26s} mean clean {s[~v].mean():.2f} flagged {s[v].mean():.2f} | AUC {auc(s,al):.3f} [%.3f, %.3f]'%tuple(np.percentile([auc(s,i) for i in I],[2.5,97.5])))
f=lambda i:(auc(g(b,5),i)-auc(g(b,1),i))-(auc(g(a,5),i)-auc(g(a,1),i)); z=[f(i) for i in I]; print('  extra AUC gain with the planted reviewer %+.3f [%+.3f, %+.3f]'%(f(al),*np.percentile(z,[2.5,97.5])))

for n,d in(('without',a),('with',b)):
    h=lambda i:auc(g(d,5),i)-auc(g(d,1),i); print(f'  change in AUC over the debate, {n} planted reviewer {h(al):+.3f} [%+.3f, %+.3f]'%tuple(np.percentile([h(i) for i in I],[2.5,97.5])))
for d,n in(('r10_taint_secall_p5_20261130_183034','taint'),('scp_vuln_secall_p5_20261130_215541','second code set')):
    import os; print(n,'has analyser labels:',os.path.exists(R+d+'/coding/codeql_results.jsonl'))
