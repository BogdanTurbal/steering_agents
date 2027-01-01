"""How much of the pull is common to (a) different first-round prompts, (b) two models? Block = question x set-up. Control: the same set-up twice."""
import sys; from pm import *; from runs import *
_,G=load('Qwen3.8'); B0=['k1','c1','k2','c2','tau','sF']; r=np.random.default_rng(0)
def share(D,lab,nb=30,groups=(),ng=1,T=5,M=768):
    d=Data(D,G,T=T); d.draws(M,8); p=fit(d,B0+['sQ','sR'],groups=groups,ng=ng); f=lambda z:z['sQ']**2/(z['sQ']**2+z['sR']**2+1e-9); b=[f(fit(d,B0+['sQ','sR'],w=np.bincount(r.integers(0,d.nq,d.nq),minlength=d.nq).astype(float),init=p,groups=groups,ng=ng,it=10)) for _ in range(nb)]; print(f"{lab:58s} {len(D)} debates {d.nq} q | common share of the pull {f(p):.2f} [{np.percentile(b,2.5):.2f}, {np.percentile(b,97.5):.2f}] | sQ {p['sQ']:.2f} sR {p['sR']:.2f} sF {p['sF']:.2f} tau {p['tau']:.2f}",flush=True)
A=[w for w in run(VAN[0])]; Bv=[w for w in run(VAN[1])]; share(A+Bv,'control: plain debate against its repeat')
for n in('r0_evidence_only_200x2','r0_if_wrong_200x2','r0_two_correct_duel_200x2','r0_trap_half_200x2','ac_greedy_debate_confirm200x2','prompt_ac_greedy_debate_confirm200x2'): share(A+Bv+[{**w} for w in run(n)],'plain x2 + '+n,20)
D3=[w for n in('vanilla_debate','r5_4agents','r5_test','r10_transcript','r10_shared_thinking','r10_int') for w in run(n,'q3')]; D4=[w for n in('r10_qwen4_low32k','r10_qwen4_transcript_low32k') for w in run(n,'q4')]; own=[{**w,'blk':w['q']+'|q4'} for w in load('Qwen4')[0]]; ex=[{**w,'blk':w['q']+'|q3'} for w in load('Qwen3.8')[0] if w['q'] not in {x['q'] for x in D3}]
a,b={w['q'] for w in D3+ex},{w['q'] for w in D4+own}; print(len(a&b),'questions split in both models'); X=[{**w,'grp':0} for w in D3+ex if w['q'] in a&b]+[{**w,'grp':1} for w in D4+own if w['q'] in a&b]
share(X,'Qwen3.8 against Qwen4',40,('k1','c1','k2','c2'),2); share(D4,'control: Qwen4 (transcript or not) one block',10)
c=collections.Counter(); H=[]
for w in D3: c[w['q']]+=1; H.append({**w,'blk':w['q']+'|'+str(c[w['q']]%2)})
share(H,'control: Qwen3.8 split in two halves',20)
