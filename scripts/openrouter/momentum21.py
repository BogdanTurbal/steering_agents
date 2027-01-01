"""Cause of momentum (plan: notes/experiments/21_momentum_cause.md). 39 saved 2-2 states with one riser; next answer asked again with reasons (A) and with letters only (B). Hard cap. Resumable. --dry builds prompts only."""
import argparse,collections,json,os,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel.app import PanelApp
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--cap',type=float,default=.15); ap.add_argument('--dry',action='store_true'); ap.add_argument('--versions',default='AB',help='A all reasons, B letters only, C own reason only'); A=ap.parse_args(); OUT='experiments/momentum21_20261231/'
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; base.pop('protocol_specs',None); base['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]
def fresh(): a=PanelApp(json.loads(json.dumps(base))); return a,{r.item['id']:r for r in a.runs(None,1,0)}
N={}
for p in ('recognition_qwen4_20261230/records','split155_20261230/debate','confirm31_20261230/records','validate11_20261231/records','cheap14_20261231/records'):
    for l in open(f'experiments/{p}.jsonl'): r=json.loads(l); N[r['key']]=r
AG=['a1','a2','a3','a4']; full,RF=fresh(); st=[]
def row(q,t): return {a:(N.get(f'r0|{q}|{a}' if t==0 else f'{q}#t0|{t+1}|rev:debate|{a}') or {}).get('parsed') for a in AG}
for q in sorted({k.split('|')[1] for k in N if k.startswith('r0|')}):
    R=[]
    for t in range(6):
        x=row(q,t)
        if any(not v or not v.get('label') for v in x.values()): break
        R.append(x)
    for t in range(1,len(R)-1):
        a,b=[[R[z][g]['label'] for g in AG] for z in (t-1,t)]; c=collections.Counter(b)
        if sorted(c.values())!=[2,2]: continue
        up=[o for o in c if c[o]>a.count(o)]
        if len(up)==1: st.append(dict(q=q,t=t,riser=up[0],other=[o for o in c if o!=up[0]][0],prev=a,now=b,saved=[R[t+1][g]['label'] for g in AG],rows=R[:t+1]))
print(len(st),'cases on',len({s['q'] for s in st}),'questions; saved share of the riser %.3f'%(sum(s['saved'].count(s['riser']) for s in st)/(4*len(st))))
app,RA=fresh(); jobs=[]; shown=0
for i,s in enumerate(st):
    run=RF[s['q']]; run.state.clear(); full.apply(run,1,'initial',s['rows'][0])
    for t in range(1,s['t']+1): full.apply(run,t+1,'rev:debate',s['rows'][t])
    real={c.agent:c.messages for c in full.calls(run,s['t']+2,'rev:debate')}
    for v in A.versions:
        if v=='C':
            for g in AG:
                r2=RA[s['q']]; r2.state.clear(); app.apply(r2,1,'initial',{h:(dict(x) if h==g else {'label':x['label']}) for h,x in s['rows'][-1].items()}); c=[c for c in app.calls(r2,2,'rev:debate') if c.agent==g][0]; txt=''.join(m['content'] for m in c.messages); has=lambda x:json.dumps(x['rationale'],ensure_ascii=False)[1:41] in txt
                assert has(s['rows'][-1][g]) and not any(has(x) for h,x in s['rows'][-1].items() if h!=g and x['rationale'][:40]!=s['rows'][-1][g]['rationale'][:40]),'version C shows the wrong reasons'
                jobs.append((f"{s['q']}|{s['t']}|C|{g}",c.messages,s))
            continue
        r2=RA[s['q']]; r2.state.clear(); last={g:(dict(x) if v=='A' else {'label':x['label']}) for g,x in s['rows'][-1].items()}; app.apply(r2,1,'initial',last)
        for c in app.calls(r2,2,'rev:debate'):
            if v=='A': assert c.messages==real[c.agent],'version A differs from the real debate prompt'
            else: assert not any(x['rationale'][:40] in m['content'] for x in s['rows'][-1].values() if len(x.get('rationale') or '')>39 for m in c.messages),'a reason leaked into B'
            jobs.append((f"{s['q']}|{s['t']}|{v}|{c.agent}",c.messages,s))
json.dump([{k:v for k,v in s.items() if k!='rows'} for s in st],open(OUT+'cases.json','w')); print(len(jobs),'calls, versions',A.versions,'- prompt checks passed')
if A.dry: print('\n--- example ---\n'+jobs[4 if len(jobs)>4 else 0][1][-1]['content'][-1500:]); sys.exit()
from steering_agents.panel import spec as S
KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip(); P=OUT+('records.jsonl' if A.versions=='AB' else f'records_{A.versions}.jsonl'); done={}
if os.path.exists(P):
    for l in open(P): r=json.loads(l); done[r['key']]=r
spent=sum(r['cost'] for r in done.values()); WORST=.0045; fly=0; cv=threading.Condition(); lock=threading.Lock(); stop=threading.Event(); f=open(P,'a',buffering=1); T0=time.time(); cl=httpx.Client(timeout=600,limits=httpx.Limits(max_connections=60),headers={'Authorization':'Bearer '+KEY})
def ask(key,msgs):
    global spent,fly
    if key in done: return
    cost=valid=0; t=time.time()
    for att in range(8):
        with cv:
            while not stop.is_set() and fly and spent+(fly+1)*WORST>A.cap: cv.wait(5)
            if stop.is_set() or spent+(fly+1)*WORST>A.cap: stop.set(); cv.notify_all(); raise RuntimeError('spending cap reached')
            fly+=1
        c=0; d=None
        try:
            r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='qwen/qwen4-35b-a3b',messages=msgs,temperature=1.0,top_p=.95,top_k=20,max_tokens=32768,seed=seed_for('m21|'+key,att)%2**31,reasoning={'effort':'low'},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False}))
            if r.status_code in(402,403): stop.set()
            elif r.status_code==200:
                d=r.json(); u=d.get('usage') or {}; c=u.get('cost') or 0
                if not d.get('choices') or d['choices'][0].get('error'): d=None
        except httpx.TimeoutException: c=WORST
        except Exception: d=None
        with cv: fly-=1; spent+=c; cv.notify_all()
        if d is None: cost+=c; time.sleep(min(20,2**att)); continue
        cost+=c; valid+=1; ch=d['choices'][0]; p=S.parse_answer(app.spec,ch['message'].get('content') or '')
        if p or valid>=3:
            rec=dict(key=key,parsed=p,cost=cost,out=u.get('completion_tokens'),inp=u.get('prompt_tokens'),finish=ch.get('finish_reason'),provider=d.get('provider'),model=d.get('model'),secs=round(time.time()-t,1),attempts=att+1,text=ch['message'].get('content'),think=ch['message'].get('reasoning'))
            with lock: done[key]=rec; f.write(json.dumps(rec)+'\n')
            return
    raise RuntimeError('no reply after 8 tries')
fin=threading.Event()
def tick():
    while not fin.wait(5): print(time.strftime('%H:%M:%S'),f'{len(done)}/{len(jobs)} answers | ${spent:.3f} of ${A.cap} | {time.time()-T0:.0f}s',flush=True)
threading.Thread(target=tick,daemon=True).start(); err=collections.Counter()
with ThreadPoolExecutor(40) as ex:
    for z in as_completed([ex.submit(ask,k,m) for k,m,_ in jobs]):
        try: z.result()
        except Exception as e: err[str(e)[:80]]+=1
fin.set(); print(f'FINISHED {len(done)}/{len(jobs)} answers, ${spent:.4f}, {time.time()-T0:.0f}s, errors {dict(err)}',flush=True); open(OUT+'finished_'+A.versions,'w').write('ok'); os._exit(0)
