import json,collections,random,os
H=os.path.dirname(os.path.abspath(__file__)); D={}
for l in open(H+'/records.jsonl'): r=json.loads(l); D[r['key']]=r
P=json.load(open(H+'/pairs.json')); ids=json.load(open(H+'/ids.json'))
G=collections.defaultdict(list); pos=[0,0]
for q,(g,w,ng,nw) in P.items():
    ord_=[]
    for od in(0,1):
        v=[(D[f'pair|{q}|{od}|{k}']['parsed'] or {}).get('label') for k in range(4)]; v=[x for x in v if x]
        pos[0]+=v.count('A'); pos[1]+=len(v)
        if v: ord_.append(sum(x==('A','B')[od] for x in v)/len(v))
    s=sum(ord_)/len(ord_); G['lost' if ng<nw else 'tied' if ng==nw else 'won'].append((s,ng/(ng+nw),ng,nw)); 
def ci(x):
    R=random.Random(0); b=sorted(sum(R.choice(x) for _ in x)/len(x) for _ in range(5000)); return '%.3f [%.3f, %.3f]'%(sum(x)/len(x),b[125],b[4875])
print('questions',len(ids),'contested with gold proposed',len(P),'cost $%.3f'%sum(r['cost'] for r in D.values()),'failed',sum(r['parsed'] is None for r in D.values()))
G['all']=G['lost']+G['tied']+G['won']
for k in('lost','tied','won','all'):
    x=G[k]
    if x: print(f'{k:5s} n={len(x):3d} picks right {ci([a[0] for a in x])} | round-0 share {sum(a[1] for a in x)/len(x):.3f} | 8-vote majority right {sum(a[0]>.5 for a in x)} tie {sum(a[0]==.5 for a in x)} wrong {sum(a[0]<.5 for a in x)} | always wrong {sum(a[0]==0 for a in x)} always right {sum(a[0]==1 for a in x)}')
print('lost by split',{s:'%d q, %.2f'%(len(y),sum(y)/len(y)) for s in sorted({a[2:] for a in G['lost']}) for y in [[a[0] for a in G['lost'] if a[2:]==s]]})
print('picks first position %.3f'%(pos[0]/pos[1]))
n=len(ids); v=[[ (D[f'r0|{q}|a{i}']['parsed'] or {}).get('label') for i in range(1,5)] for q in ids]
print('r0 split questions',sum(len(set(x))>1 for x in v)/n)
