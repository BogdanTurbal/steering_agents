"""Challenge test: each agent sees one rival answer, no names or counts (plan: notes/experiments/15_challenge_test.md). Hard cap. Resumable."""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=500); ap.add_argument('--cap',type=float,default=.15); A,_=ap.parse_known_args()
OUT='experiments/challenge15_20261231/'; KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip()
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; base.pop('protocol_specs',None)
CLOSE='Verify your previous answer. In the rationale, write a short verification note that identifies the single most important point that affects correctness. Then give your final answer in the same required format.'
def mk(p): c=json.loads(json.dumps(base)); c['protocols']=[p]; a=PanelApp(c); return a,{r.item['id']:r for r in a.runs(None,1,0)}
deb,RD=mk({'id':'debate','type':'debate','orchestrator_policy':'on_tie'}); sol,RS=mk({'id':'solo','type':'independent','orchestrator_policy':'never','prompts':{'close':CLOSE}})
V={r['key']:r for r in map(json.loads,open('experiments/validate11_20261231/records.jsonl'))}; gold={}
for l in open('data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
done161=set(json.load(open(OUT+'complete161.json'))); jobs=[]
for q in sorted(done161):
    r0={f'a{i}':V[f'r0|{q}|a{i}']['parsed'] for i in range(1,5)}; L=[r0[f'a{i}']['label'] for i in range(1,5)]
    if gold[q] not in L: continue
    sol.apply(RS[q],1,'initial',r0); cs={c.agent:c for ph in sol.phases(2) for c in sol.calls(RS[q],2,ph)}; o=sol.inputs[q]['options']
    for i in range(1,5):
        for riv in sorted(set(L)-{L[i-1]}):
            m=json.loads(json.dumps(cs[f'a{i}'].messages)); assert m[-1]['content'].count(CLOSE)==1; m[-1]['content']=m[-1]['content'].replace(CLOSE,f'Another possible answer is ({riv}) {o[riv]}. Consider whether it is better than your answer.\n\n'+CLOSE); jobs.append((f'ch|{q}|a{i}|{L[i-1]}|{riv}',m))
random.Random(15).shuffle(jobs); print(len({j[0].split('|')[1] for j in jobs}),'questions',len(jobs),'calls',flush=True)
if '--dry' in sys.argv: print(json.dumps(jobs[0],indent=1)[-3500:],flush=True); os._exit(0)
P=OUT+'records.jsonl'; done={}
if os.path.exists(P):
    for l in open(P): r=json.loads(l); done[r['key']]=r
spent=sum(r['cost'] for r in done.values()); lock=threading.Lock(); f=open(P,'a',buffering=1); stop=threading.Event(); T0=time.time(); WORST=.0045; fly=0; cv=threading.Condition(); calls=ThreadPoolExecutor(700)
cl=httpx.Client(timeout=600,limits=httpx.Limits(max_connections=260),headers={'Authorization':'Bearer '+KEY})
def ask(key,msgs,parse):
    global spent,fly
    if key in done: return done[key]['parsed'] or {'failed':True}
    cost=valid=0; t=time.time()
    for att in range(8):
        with cv:
            while not stop.is_set() and fly and (fly>=60 or spent+(fly+1)*WORST>A.cap): cv.wait(5)
            if stop.is_set() or spent+(fly+1)*WORST>A.cap: stop.set(); cv.notify_all(); raise RuntimeError('spending cap reached')
            fly+=1
        c=0; d=None
        try:
            r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='qwen/qwen4-35b-a3b',messages=msgs,temperature=1.0,top_p=.95,top_k=20,max_tokens=32768,seed=seed_for(key,att)%2**31,
              reasoning={'effort':'low'},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False}))
            if r.status_code in(402,403): stop.set()
            elif r.status_code==200:
                d=r.json(); u=d.get('usage') or {}; c=u.get('cost') or 0
                if not d.get('choices') or d['choices'][0].get('error'): d=None
        except httpx.TimeoutException: c=WORST   # may still be billed
        except Exception: d=None
        with cv: fly-=1; spent+=c; cv.notify_all()
        if d is None: time.sleep(min(20,2**att)); continue
        cost+=c; valid+=1; ch=d['choices'][0]; p=parse(ch['message'].get('content') or '')
        if p or valid>=3:
            rec=dict(key=key,parsed=p,cost=cost,out=u.get('completion_tokens'),inp=u.get('prompt_tokens'),finish=ch.get('finish_reason'),provider=d.get('provider'),secs=round(time.time()-t,1),attempts=att+1,text=ch['message'].get('content'),think=ch['message'].get('reasoning'))
            with lock: done[key]=rec; f.write(json.dumps(rec)+'\n')
            return p or {'failed':True}
    raise RuntimeError('no reply after 8 tries')
T0=time.time(); fin=threading.Event(); err=collections.Counter(); PA=lambda t:S.parse_answer(sol.spec,t)
def tick():
    while not fin.wait(10): print(time.strftime('%H:%M:%S'),f'{len(done)}/{len(jobs)} answers | ${spent:.4f} of ${A.cap} hard cap | {time.time()-T0:.0f}s',flush=True)
threading.Thread(target=tick,daemon=True).start()
for z in as_completed([calls.submit(ask,k,m,PA) for k,m in jobs]):
    try: z.result()
    except Exception as e: err[str(e)[:80]]+=1
fin.set(); print(f'FINISHED {len(done)}/{len(jobs)} ${spent:.4f} {time.time()-T0:.0f}s errors {dict(err)}',flush=True); os._exit(0)
