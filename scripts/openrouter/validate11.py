"""Validates the frozen firmness formula on NEW questions (plan: notes/experiments/11_validate_formula.md). Every split gets one private re-check per agent and plain debate stopped at agreement.
Hard cap: a call starts only if spent + worst case of all calls in flight stays under --cap. Resumable."""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=500); ap.add_argument('--cap',type=float,default=1.0); A=ap.parse_args()
OUT='experiments/validate11_20261231/'; KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip()
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; base.pop('protocol_specs',None)
CLOSE='Verify your previous answer. In the rationale, write a short verification note that identifies the single most important point that affects correctness. Then give your final answer in the same required format.'
def mk(p): c=json.loads(json.dumps(base)); c['protocols']=[p]; a=PanelApp(c); return a,{r.item['id']:r for r in a.runs(None,1,0)}
deb,RD=mk({'id':'debate','type':'debate','orchestrator_policy':'on_tie'}); sol,RS=mk({'id':'solo','type':'independent','orchestrator_policy':'never','prompts':{'close':CLOSE}})
order=list(RD); used=set(order[:100])|set(json.load(open('experiments/recognition_qwen4_20261230/ids.json')))|set(json.load(open('experiments/confirm31_20261230/ids.json')))
fresh=sorted(q for q in order if q not in used); random.Random('validate11').shuffle(fresh); ids=fresh[:A.n]; print(len(fresh),'unused questions, using',len(ids),flush=True); json.dump(ids,open(OUT+'ids.json','w'))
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
            while not stop.is_set() and fly and (fly>=150 or spent+(fly+1)*WORST>A.cap): cv.wait(5)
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
def rounds(app,run,r0,T):
    app.apply(run,1,'initial',r0)
    for t in range(2,T+1):
        for ph in app.phases(t):
            cs=app.calls(run,t,ph); fs=[(c,calls.submit(ask,c.key,c.messages,(lambda x,c=c:app.parse(c,x)))) for c in cs]; res={c.agent:x.result() for c,x in fs}; app.apply(run,t,ph,res)
            if len(res)==4 and len({x.get('label') for x in res.values()})==1 and None not in {x.get('label') for x in res.values()}: return   # all agree: stop
cnt=collections.Counter()
def question(q):
    fs=[(c.agent,calls.submit(ask,f'r0|{q}|{c.agent}',c.messages,lambda t:S.parse_answer(deb.spec,t))) for c in deb.calls(RD[q],1,'initial')]; r0={a:x.result() for a,x in fs}; cnt['r0']+=1
    v={x.get('label') for x in r0.values()}
    if len(v)==1 or None in v: return
    cnt['split']+=1
    with ThreadPoolExecutor(2) as ex:
        for z in [ex.submit(rounds,deb,RD[q],dict(r0),6),ex.submit(rounds,sol,RS[q],dict(r0),2)]: z.result()
    cnt['done']+=1
def log(m): print(time.strftime('%H:%M:%S'),m,flush=True)
fin=threading.Event()
def tick():
    while not fin.wait(10): log(f"round 0 done {cnt['r0']}/{len(ids)} | splits finished {cnt['done']}/{cnt['split']} | ${spent:.3f} of ${A.cap} cap | {time.time()-T0:.0f}s")
threading.Thread(target=tick,daemon=True).start(); err=collections.Counter()
with ThreadPoolExecutor(110) as ex:
    for z in as_completed([ex.submit(question,q) for q in ids]):
        try: z.result()
        except Exception as e: err[str(e)[:100]]+=1
fin.set(); log(f"FINISHED: {dict(cnt)} ${spent:.3f} {time.time()-T0:.0f}s errors {dict(err)}"); os._exit(0)
