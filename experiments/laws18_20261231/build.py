"""One dataset per part of the multi-agent system. Questions are split once: 50% search, 25% choose, 25% final test (by question, same split everywhere).
Choice sets: X (sets,K,features), y one-hot, m mask. Binary sets: X, y."""
import json,glob,gzip,os,collections,hashlib,numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); B=os.environ.get('BF','../../../followup')+'/results/deltaai/runs/'; E='../'; K=8; rng=np.random.default_rng(0)
gold={}
for l in open('../../data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
def part(q): h=int(hashlib.md5(q.encode()).hexdigest(),16)%4; return 0 if h<2 else h-1   # 0 search, 1 choose, 2 test
# ---------- debates: list of dict(q, model, H=[labels round 0..T])
deb=[]
for n in ('vanilla_debate_confirm200x2_20261228_053716','vanilla_debate_confirm_repeat2_200x2_20261229_030259','ac_greedy_debate_confirm200x2_20261228_145527','prompt_ac_greedy_debate_confirm200x2_20261228_145529'):
    d=collections.defaultdict(dict)
    for l in open(B+f'healthcare_{n}/panel/decisions.jsonl'): r=json.loads(l); d[r['run']][r['round']]=[r['labels'].get(f'a{i}') for i in range(1,5)]
    for k,v in d.items(): deb.append(dict(q=k.split('#')[0],model='Qwen3.8',plain=n.startswith('vanilla'),H=[v[t] for t in range(6)]))
for n in ('vanilla_debate_20261218_005947','r5_4agents_20261218_082741','top_accuracy_debate_20261220_201210','ac_greedy_debate_20261220_201210','sc_greedy_debate_20261220_201210','ac_greedy_debate_anon_20261220_231441','prompt_ac_greedy_debate_20261220_233658','prompt96_ac_greedy_debate_20261221_013457'):
    d=collections.defaultdict(dict)
    for f in glob.glob(f'../../results/deltaai/runs/healthcare_{n}/panel/records*.gz'):
        for l in gzip.open(f,'rt'):
            r=json.loads(l)
            if r['phase'].split(':')[0] in('initial','rev') and r['agent'][0]=='a': d[r['run']][(r['t']-1,r['agent'])]=(r.get('parsed') or {}).get('label')
    for k,v in d.items(): deb.append(dict(q=k.split('#')[0],model='Qwen3.8',plain=n.startswith(('vanilla','r5_4')),H=[[v.get((t,f'a{i}')) for i in range(1,5)] for t in range(6)]))
Q4={'03':['recognition_qwen4_20261230/records.jsonl','split155_20261230/debate.jsonl','split155_20261230/solo.jsonl'],'05':['confirm31_20261230/records.jsonl'],'11':['validate11_20261231/records.jsonl'],'14':['cheap14_20261231/records.jsonl']}
first=[];firm=[]
for s,fs in Q4.items():
    N={}
    for f in fs:
        for l in open(E+f): r=json.loads(l); N[r['key']]=((r.get('parsed') or {}).get('label'),r['out'])
    for q in sorted({k.split('|')[1] for k in N if k.startswith('r0|')}):
        a=[N.get(f'r0|{q}|a{i}',(None,0)) for i in range(1,5)]; l0=[x[0] for x in a]
        if None in l0: continue
        first.append(dict(q=q,l=l0,tok=[x[1] for x in a],g=gold[q])); H=[l0]
        for t in range(2,7):
            z=[N.get(f'{q}#t0|{t}|rev:debate|a{i}') for i in range(1,5)]
            if None in z: break
            H.append([x[0] for x in z])
        if len(H)>1: deb.append(dict(q=q,model='Qwen4',plain=True,H=H))
        z=[N.get(f'{q}#t0|2|rev:solo|a{i}') for i in range(1,5)]
        if None not in z: firm.append(dict(q=q,l0=l0,s=[x[0] for x in z],tok=[x[1] for x in a],g=gold[q],h1=H[1] if len(H)>1 else None))
json.dump(dict(deb=deb,first=first,firm=firm,gold=gold),open('all.json','w'))
def save(name,X,Y,M,q,tag,names):
    q=np.array(q); np.savez_compressed(name,X=np.array(X,np.float32),y=np.array(Y,np.float32),m=np.array(M,np.float32) if M is not None else np.zeros(0),q=q,tag=np.array(tag),part=np.array([part(z) for z in q]),names=np.array(names)); print(f'{name:12s} {len(q):6d} rows, {len(set(q))} questions, by part {np.bincount([part(z) for z in q])}, features {names}',flush=True)
def pad(rows): return rows+[[0]*len(rows[0])]*(K-len(rows))
# ---------- 1 supply: chance that the next answer repeats a given earlier answer, or is new
sc=collections.defaultdict(list)
for l in open(B+'healthcare_sc20_vote_confirm200x2_20261228_145528/panel/decisions.jsonl'): r=json.loads(l); sc[r['id']]+=[x for x in r['labels'].values() if x]
for f in glob.glob('../../results/deltaai/runs/healthcare_sc20_vote_20261218_005945/panel/records*.gz'):
    for l in gzip.open(f,'rt'):
        r=json.loads(l); x=(r.get('parsed') or {}).get('label')
        if x: sc[r['run'].split('#')[0]].append(x)
json.dump(sc,open('samples.json','w')); X,Y,M,Q,T=[],[],[],[],[]
def urn(q,see,nx,tag):
    c=collections.Counter(see); O=list(c)
    if len(O)+1>K: return
    n=len(see); mx=max(c.values()); R=[[c[o],n,len(O),0,max([c[z] for z in O if z!=o] or [0])] for o in O]+[[0,n,len(O),1,mx]]; j=O.index(nx) if nx in c else len(O)
    X.append(pad(R)); Y.append([float(i==j) for i in range(K)]); M.append([float(i<=len(O)) for i in range(K)]); Q.append(q); T.append(tag)
for q,v in sc.items():
    for n in (1,2,3,4,6,8,12,16):
        for _ in range(6): p=rng.permutation(len(v)); urn(q,[v[i] for i in p[:n]],v[p[n]],'Qwen3.8')
for w in first:
    for n in (1,2,3): p=rng.permutation(4); urn(w['q'],[w['l'][i] for i in p[:n]],w['l'][p[n]],'Qwen4')
save('supply.npz',X,Y,M,Q,T,['n','total','kinds','isnew','rival'])
# ---------- 2 trust: which answer is right, given the first answers only (last option = none of them)
X,Y,M,Q,T=[],[],[],[],[]
def tru(q,see,tag):
    c=collections.Counter(see); O=list(c)
    if len(O)+1>K: return
    n=len(see); mx=max(c.values()); R=[[c[o],n,len(O),0,max([c[z] for z in O if z!=o] or [0])] for o in O]+[[0,n,len(O),1,mx]]; g=gold[q]; j=O.index(g) if g in c else len(O)
    X.append(pad(R)); Y.append([float(i==j) for i in range(K)]); M.append([float(i<=len(O)) for i in range(K)]); Q.append(q); T.append(tag)
for q,v in sc.items():
    for n in (2,3,4,6,8,12,16,20):
        for _ in range(4): p=rng.permutation(len(v)); tru(q,[v[i] for i in p[:n]],'Qwen3.8')
for w in first: tru(w['q'],w['l'],'Qwen4')
save('trust.npz',X,Y,M,Q,T,['n','total','kinds','none','rival'])
# ---------- 3 movement: one agent's next answer, any round, panel not yet unanimous
X,Y,M,Q,T,Rt=[],[],[],[],[],[]; novel=tot=0
for w in deb:
    H=w['H']
    for t in range(len(H)-1):
        cur=H[t]
        if None in cur or len(set(cur))==1: continue
        for i in range(4):
            nx=H[t+1][i]
            if not nx: continue
            O=sorted(set(cur)); tot+=1
            if nx not in O: novel+=1; continue
            held=0
            for u in range(t-1,-1,-1):
                if H[u][i]==cur[i]: held+=1
                else: break
            pr=[sum(cur[j]==o for j in range(4) if j!=i) for o in O]; f0=[H[0].count(o) for o in O]
            pv=[(H[t-1].count(o) if t else 0) for o in O]
            R=[[float(cur[i]==o),pr[a],held*float(cur[i]==o),t,f0[a],pr[a]+(cur[i]==o)-pv[a] if t else 0,max([pr[b]+(cur[i]==O[b]) for b in range(len(O)) if b!=a]),float(H[0][i]==o)] for a,o in enumerate(O)]
            X.append(pad(R)); Y.append([float(k<len(O) and O[k]==nx) for k in range(K)]); M.append([float(k<len(O)) for k in range(K)]); Q.append(w['q']); T.append(w['model']+('' if w['plain'] else ' varied')); Rt.append(t)
print('movement: answers outside the current ones, left out',novel,'of',tot); save('move.npz',X,Y,M,Q,T,['own','peers','held','round','first','gain','rival','mine0'])
# ---------- 4 readout: which answer is right, after one round (only questions where someone proposed it)
X,Y,M,Q,T=[],[],[],[],[]
def ex(l0,O): 
    e=np.zeros(len(O))
    for i in range(4): u=np.array([1.32*(l0[i]==o)+(0,1.1,2.29,3.5)[sum(l0[j]==o for j in range(4) if j!=i)] for o in O]); p=np.exp(u-u.max()); e+=p/p.sum()
    return e
for w in deb:
    l0,h1=w['H'][0],w['H'][1]
    if None in l0 or len(set(l0))==1: continue
    O=sorted(set(l0)|{x for x in h1 if x}); g=gold[w['q']]
    if g not in O or len(O)>K: continue
    e=ex(l0,O); hd=[sum(l0[i]==o==h1[i] for i in range(4)) for o in O]
    R=[[l0.count(o),h1.count(o),hd[a],h1.count(o)-e[a],max(l0.count(z) for z in O if z!=o),max(h1.count(z) for z in O if z!=o)] for a,o in enumerate(O)]
    X.append(pad(R)); Y.append([float(k<len(O) and O[k]==g) for k in range(K)]); M.append([float(k<len(O)) for k in range(K)]); Q.append(w['q']); T.append(w['model']+('' if w['plain'] else ' varied'))
save('readout.npz',X,Y,M,Q,T,['votes0','votes1','kept','surprise','rival0','rival1'])
# ---------- 5 firmness: does an agent keep its answer in a private re-check (Qwen4 splits)
X,Y,Q=[],[],[]
for w in firm:
    if len(set(w['l0']))==1: continue
    for i in range(4):
        if w['s'][i]: X.append([sum(w['l0'][j]==w['l0'][i] for j in range(4) if j!=i),np.log2(max(1,w['tok'][i])),np.log2(max(1,np.mean(w['tok']))),len(set(w['l0']))]); Y.append(float(w['s'][i]==w['l0'][i])); Q.append(w['q'])
save('firm.npz',X,Y,None,Q,['Qwen4']*len(Q),['agree','logtok','logtokpanel','kinds'])
# ---------- 6 difficulty: is an agent right, from its own text length and the panel's agreement
X,Y,Q=[],[],[]
for w in first:
    for i in range(4): X.append([sum(w['l'][j]==w['l'][i] for j in range(4) if j!=i),np.log2(max(1,w['tok'][i])),np.log2(max(1,np.mean(w['tok'])))]); Y.append(float(w['l'][i]==w['g'])); Q.append(w['q'])
save('right.npz',X,Y,None,Q,['Qwen4']*len(Q),['agree','logtok','logtokpanel'])
