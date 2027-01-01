"""Does shaking up the first round give more variety, and does that help? Q3 runs on the same 200 questions x 2, against plain first answers."""
import os
import json,glob,collections,numpy as np
R=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/healthcare_'; rng=np.random.default_rng(0)
def rd(g):
    d=collections.defaultdict(dict); G={}
    for l in open(g+'/panel/decisions.jsonl'): r=json.loads(l); d[r['run']][r['round']]=[x for x in r['labels'].values() if x]; G[r['run']]=r['gold']
    return d,G
def cr(h,g):
    if not h: return 0.
    c=collections.Counter(h); m=max(c.values()); t=[o for o in c if c[o]==m]; return (g in t)/len(t)
def me(d,G,ks): return np.array([[len(set(d[k][0])),len(set(d[k][0]))>1,G[k] in d[k][0],np.mean([x==G[k] for x in d[k][0]] or [0]),cr(d[k][0],G[k]),cr(d[k][max(d[k])],G[k])] for k in ks],float)
b,G=rd(glob.glob(R+'vanilla_debate_confirm200x2_2*')[0]); ks=sorted(b); q=np.array([k.split('#')[0] for k in ks]); u,ix=np.unique(q,return_inverse=True); I=rng.integers(0,len(u),(5000,len(u))); base=me(b,G,ks)
print('columns: different answers | split | right answer present | single agent right | vote right | final right'); print('plain',base.mean(0).round(3).tolist())
for n in ('vanilla_debate_confirm_repeat2_200x2_2*','prompt_ac_greedy_debate_confirm200x2_2*','ac_greedy_debate_confirm200x2_2*','r0_if_wrong_200x2_2*','r0_evidence_only_200x2_2*','r0_trap_half_200x2_2*'):
    d,_=rd(glob.glob(R+n)[0]); m=me(d,_,sorted(d)); assert [k.split("#")[0] for k in sorted(d)]==list(q); e=m-base; c=[np.percentile((np.bincount(ix,e[:,j])[I].sum(1))/(2*len(u)),[2.5,97.5]) for j in range(6)]; print(n[:34],m.mean(0).round(3).tolist(),'\n     change '+' | '.join('%+.3f [%+.3f, %+.3f]'%(e[:,j].mean(),*c[j]) for j in range(6)))
