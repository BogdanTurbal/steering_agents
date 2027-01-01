"""Results of the paid tests of note 34."""
import json,collections,os,numpy as np; rng=np.random.default_rng(0); F='../family26_20261231/'
ci=lambda v:(lambda v:'%+.3f [%+.3f, %+.3f] n=%d'%(v.mean(),*np.percentile(v[rng.integers(0,len(v),(5000,len(v)))].mean(1),[2.5,97.5]),len(v)))(np.array(v,float)) if len(v) else '-'
def lab(f): return {z['key']:z['parsed']['label'] for z in map(json.loads,open(f)) if z['parsed']}
def tie(h,g): c=collections.Counter(h); m=max(c.values()); return (c[g]==m)/sum(x==m for x in c.values())
G=dict(medqa={j['id']:j['gold'] for j in map(json.loads,open(F+'medqa.jsonl'))},ours=json.load(open('../laws18_20261231/all.json'))['gold']); R0=dict(medqa={**lab(F+'gemma_medqa.jsonl'),**lab(F+'gemma_medqa2.jsonl')},ours=lab(F+'gemma_mx.jsonl'))
def panels(s):
    N=R0[s]; o={}
    for q in sorted({k.split('|')[1] for k in N if k[:3]=='r0|'}):
        h=[N.get(f'r0|{q}|a{i}') for i in range(1,5)]
        if None not in h: o[q]=h
    return o
L=lab('paid_look.jsonl'); I=json.load(open('look_items.json')); print('LOOK IT UP')
for s in('medqa','ours'):
    un=[h[0]==G[s][q] for q,h in panels(s).items() if len(set(h))==1]; pr=np.mean(un); E={}
    for ok in(False,True):
        r=[];u=[];sw=[]
        for x in I:
            if x['s']!=s or (x['panel']==x['gold'])!=ok: continue
            a=[L.get(f'{arm}|{s}|{x["q"]}|{n}') for arm in('related','unrelated') for n in(0,1)]
            if None in a: continue
            y=[z==x['gold'] for z in a]; r.append(np.mean(y[:2])); u.append(np.mean(y[2:])); sw.append([np.mean([z!=x['panel'] for z in a[:2]]),np.mean([z!=x['panel'] for z in a[2:]])])
        r,u=np.array(r),np.array(u); E[ok]=(r,u); print(f'  {s}, all 4 {"right" if ok else "wrong"}: right with related {r.mean():.3f}, unrelated {u.mean():.3f}; leaves the panel answer {np.mean(sw,0).round(2)} | related minus unrelated {ci(r-u)}')
    d1,d0=E[True][0]-E[True][1],E[False][0]-E[False][1]; B=[pr*rng.choice(d1,len(d1)).mean()+(1-pr)*rng.choice(d0,len(d0)).mean() for _ in range(5000)]; print('  %s: %.3f of %d agreed panels right; weighted effect %+.3f [%+.3f, %+.3f]; one related answer over agreed panels %.3f, unrelated %.3f'%(s,pr,len(un),pr*d1.mean()+(1-pr)*d0.mean(),*np.percentile(B,[2.5,97.5]),pr*E[True][0].mean()+(1-pr)*E[False][0].mean(),pr*E[True][1].mean()+(1-pr)*E[False][1].mean()))
if os.path.exists('paid_showfirm.jsonl'):
    RE=lab('paid_recheck.jsonl'); SF=lab('paid_showfirm.jsonl'); print('FIRMNESS'); A=collections.defaultdict(list); eq=[]
    def path(get,l0):
        H=[l0]
        for t in range(2,7):
            if len(set(H[-1]))==1: break
            h=[get(t,i) for i in range(1,5)]
            if None in h: return None
            H.append(h)
        return H
    for s in('medqa','ours'):
        N=R0[s]
        for q,l in panels(s).items():
            if len(set(l))==1: continue
            c=[RE.get(f'{s}|{q}|a{i}') for i in range(1,5)]; g=G[s][q]; P=path(lambda t,i:N.get(f'{q}|{t}|a{i}'),l)
            if None in c or not P: continue
            fm=collections.Counter(a for a,b in zip(l,c) if a==b); v=collections.Counter(l); S=path(lambda t,i:SF.get(f'{s}|{q}|{t}|a{i}'),l); a=max(v,key=v.get); b=min(v,key=v.get); lone=sorted(v.values())==[1,3] and fm[b] and fm[a]<3
            o=[z for z in v if z!=g and v[z]==v[g]] if g in v else []
            if o: eq.append(fm[g]/v[g]-np.mean([fm[z]/v[z] for z in o]))
            for k in(s,'both'): A[k].append((tie(l,g),tie(c,g),tie(list(fm.elements()) or l,g),tie(P[-1],g),np.nan if S is None else tie(S[-1],g),float(b==g) if lone else np.nan,0<sum(fm.values())<4))
    for k,X in A.items():
        X=np.array(X,float); m=~np.isnan(X[:,4])&(X[:,6]==1); z=~np.isnan(X[:,5]); print(f'  {k}: {len(X)} splits, {int(X[:,6].sum())} mixed firm/wavering\n    vote {X[:,0].mean():.3f}, re-check vote {X[:,1].mean():.3f}, firm only {X[:,2].mean():.3f}, debate {X[:,3].mean():.3f} | minus debate: re-check vote {ci(X[:,1]-X[:,3])}, firm only {ci(X[:,2]-X[:,3])}')
        if m.any(): print(f'    SHOWN {X[m,4].mean():.3f}, plain debate {X[m,3].mean():.3f}, vote {X[m,0].mean():.3f} | shown minus plain {ci(X[m,4]-X[m,3])}')
        if z.any(): print(f'    firm lone agent, some waverer in the 3: lone right {X[z,5].mean():.2f}, debate {X[z,3].mean():.2f} | {ci(X[z,5]-X[z,3])}')
    print('  equal votes, right answer firmer by',ci(eq))
