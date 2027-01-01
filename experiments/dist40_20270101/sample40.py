"""30 separate Gemma answers on 60 questions. Same prompt and settings as family26_20261231/remote.py. Hard stop $0.15, resumable. COSTS MONEY."""
import json,sys,os,random,time,threading,collections
HERE=os.path.dirname(os.path.abspath(__file__))+'/'; ROOT=os.path.abspath(HERE+'../..'); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel.app import PanelApp; import httpx; from concurrent.futures import ThreadPoolExecutor
N=30; CAP=.15; OUT=HERE+'gemma40.jsonl'; FILES=dict(medqa='experiments/family26_20261231/medqa.jsonl',ours='data/demian/healthcare/data.jsonl')
if not os.path.exists(HERE+'items.json'):
    L=ROOT+'/experiments/laws18_20261231/'; sc=json.load(open(L+'samples.json')); a=json.load(open(L+'all.json')); g=a['gold']; r=random.Random(40); q4={w['q']:sum(x==w['g'] for x in w['l']) for w in a['first'] if None not in w['l']}
    sh={q:v.count(g[q])/len(v) for q,v in sc.items() if q in q4}; E=sorted(q for q in sh if q4[q]==4 and sh[q]>=.8); H=sorted(q for q in sh if q4[q]==0 and sh[q]<=.2); M=sorted(json.loads(l)['id'] for l in open(FILES['medqa'])); print(len(E),'easy and',len(H),'hard candidates')
    json.dump([['medqa','ordinary',q] for q in r.sample(M,20)]+[['ours','easy',q] for q in r.sample(E,20)]+[['ours','hard',q] for q in r.sample(H,20)],open(HERE+'items.json','w'))
I=json.load(open(HERE+'items.json')); MS={}; LB={}
for s,p in FILES.items():
    b=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); LB[s]=sorted({json.loads(l)['gold'] for l in open(p)}); b['benchmark_spec'].update(data=os.path.abspath(p),labels=LB[s]); [b.pop(k,None) for k in('protocol_specs','config_path')]; b['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]; app=PanelApp(b); R={r.item['id']:r for r in app.runs(None,1,0)}
    for t,_,q in I:
        if t==s: R[q].state.clear(); MS[q]=[dict(x) for x in [c for c in app.calls(R[q],1,'initial') if c.agent=='a1'][0].messages]; MS[q][-1]['content']+='\n\nBefore the JSON, think in at most 100 words. Then write the JSON on a new line.'
def parse(t,L):
    i=t.rfind('{"label"'); i=t.rfind('{') if i<0 else i
    try: d=json.loads(t[i:t.rfind('}')+1]); return d['label'] if d.get('label') in L else None
    except Exception: return None
done={}; spent=0
if os.path.exists(OUT):
    for l in open(OUT): z=json.loads(l); done[z['key']]=z; spent+=z['cost']
lock=threading.Lock(); fly=0; err=collections.Counter(); t0=time.time(); f=open(OUT,'a',buffering=1); cl=httpx.Client(timeout=60,limits=httpx.Limits(max_connections=50),headers={'Authorization':'Bearer '+open(os.path.expanduser('~/.config/openrouter.key')).read().strip()})
def go(j):
    global spent,fly
    k,s,q=j; c=0; d=None; x=''
    for a in range(4):
        with lock:
            if spent+(fly+1)*.0003>CAP: err['cap']+=1; break
            fly+=1
        y=0
        try:
            w=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='google/gemma-4-26b-a4b-it',messages=MS[q],temperature=1.0,top_p=.95,top_k=64,max_tokens=1000,reasoning={'enabled':False},usage={'include':True})).json(); y=float((w.get('usage') or {}).get('cost') or 0)
            if 'choices' in w: x=w['choices'][0]['message'].get('content') or ''; d=parse(x,LB[s])
            else: err[str(w.get('error'))[:80]]+=1; time.sleep(1+2*a)
        except Exception as e: err[type(e).__name__]+=1; time.sleep(1+a)
        with lock: fly-=1; spent+=y; c+=y
        if d: break
    with lock:
        done[k]=z=dict(key=k,label=d,text=x,cost=c)
        if d or c: f.write(json.dumps(z)+'\n')
        if len(done)%200==0: print(f'{len(done)}/{len(I)*N} answers, {time.time()-t0:.0f}s, ${spent:.4f} of ${CAP}',flush=True)
J=[(f'{s}|{q}|{n}',s,q) for n in range(N) for s,_,q in I]; J=[j for j in J if not(j[0] in done and done[j[0]]['label'])]; print(len(J),'calls',flush=True); list(ThreadPoolExecutor(40).map(go,J)); print(f'{sum(bool(z["label"]) for z in done.values())} good answers, ${spent:.4f}, {dict(err)}, {time.time()-t0:.0f}s\nFINISHED',flush=True)
