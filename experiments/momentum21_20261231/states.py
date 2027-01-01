"""All saved split states with reasons: list of dict(model,q,t,now,prev,next,rat,setname). Qwen4 from OpenRouter runs, Qwen3.8 from local transcripts."""
import json,gzip,glob,collections
AG=['a1','a2','a3','a4']; OUT=[]
def add(M,q,run,R):
    for t in range(len(R)-1):
        if any(not R[z][g] or not R[z][g].get('label') for z in (t,t+1) for g in AG) or (t and any(not R[t-1][g] or not R[t-1][g].get('label') for g in AG)): continue
        now=[R[t][g]['label'] for g in AG]
        if len(set(now))==1: continue
        OUT.append(dict(M=M,q=q,run=run,t=t,now=now,prev=[R[t-1][g]['label'] for g in AG] if t else None,next=[R[t+1][g]['label'] for g in AG],rat=[R[t][g].get('rationale') or '' for g in AG],nrat=[R[t+1][g].get('rationale') or '' for g in AG]))
N={}
for p in ('recognition_qwen4_20261230/records','split155_20261230/debate','confirm31_20261230/records','validate11_20261231/records','cheap14_20261231/records'):
    for l in open(f'../{p}.jsonl'): r=json.loads(l); N[r['key']]=r.get('parsed')
for q in sorted({k.split('|')[1] for k in N if k.startswith('r0|')}):
    R=[{g:N.get(f'r0|{q}|{g}' if t==0 else f'{q}#t0|{t+1}|rev:debate|{g}') for g in AG} for t in range(6)]; add('Qwen4',q,q,R)
for n in ('vanilla_debate_20261218_005947','r5_4agents_20261218_082741'):
    d=collections.defaultdict(dict)
    for f in glob.glob(f'../../results/deltaai/runs/healthcare_{n}/panel/records*.gz'):
        for l in gzip.open(f,'rt'):
            r=json.loads(l)
            if r['phase'] in('initial',) or r['phase'].startswith('rev:'):
                if r['agent'] in AG: d[r['run']][(r['t']-1,r['agent'])]=r.get('parsed')
    for k,v in d.items(): add('Qwen3.8',k.split('#')[0],n+k,[{g:v.get((t,g)) for g in AG} for t in range(6)])
json.dump(OUT,open('states.json','w'))
c=collections.Counter((s['M'],'first' if s['t']==0 else 'later') for s in OUT); print(c,{M:len({s['q'] for s in OUT if s['M']==M and s['t']}) for M in('Qwen4','Qwen3.8')})
import random; random.seed(3)
for s in random.sample([s for s in OUT if s['M']=='Qwen4' and s['t'] and sorted(collections.Counter(s['now']).values())==[2,2]],5):
    print('\n',s['q'],'round',s['t'],'prev',s['prev'],'now',s['now'],'next',s['next']); [print('   ',g,'SWITCHED' if a!=b else 'kept    ',a,'|',r[:330]) for g,a,b,r in zip(AG,s['now'],s['prev'],s['rat'])]
