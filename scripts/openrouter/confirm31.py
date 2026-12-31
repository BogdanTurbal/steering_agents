"""Confirmation on FRESH questions (plan: notes/experiments/05_confirm_lone_dissenter.md).
Round 0 for N new questions; for every 3-1 split: plain debate, 8 blind comparisons, and one private re-check per agent (solo round 1).
  python scripts/openrouter/confirm31.py --n 650 --cap 1.55     (resumes from records.jsonl)"""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--n',type=int,default=650); ap.add_argument('--cap',type=float,default=1.55); A=ap.parse_args()
OUT='experiments/confirm31_20261230/'; KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip()
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; base.pop('protocol_specs',None)
CLOSE='Verify your previous answer. In the rationale, write a short verification note that identifies the single most important point that affects correctness. Then give your final answer in the same required format.'
def mk(p): c=json.loads(json.dumps(base)); c['protocols']=[p]; a=PanelApp(c); return a,{r.item['id']:r for r in a.runs(None,1,0)}
deb,RD=mk({'id':'debate','type':'debate','orchestrator_policy':'on_tie'}); sol,RS=mk({'id':'solo','type':'independent','orchestrator_policy':'never','prompts':{'close':CLOSE}})
order=list(RD); used=set(order[:100])|set(json.load(open('experiments/recognition_qwen4_20261230/ids.json')))
fresh=sorted(q for q in order if q not in used); random.Random('confirm31').shuffle(fresh); ids=fresh[:A.n]; json.dump(ids,open(OUT+'ids.json','w'))
P=OUT+'records.jsonl'; done={}
if os.path.exists(P):
    for l in open(P): r=json.loads(l); done[r['key']]=r
spent=sum(r['cost'] for r in done.values()); lock=threading.Lock(); f=open(P,'a',buffering=1); stop=threading.Event(); T0=time.time(); slot=threading.Semaphore(240); calls=ThreadPoolExecutor(700)
cl=httpx.Client(timeout=600,limits=httpx.Limits(max_connections=260),headers={'Authorization':'Bearer '+KEY})
def ask(key,msgs,parse):
    global spent
    if key in done: return done[key]['parsed'] or {'failed':True}
    cost=toks=valid=0; t=time.time()
    for att in range(8):
        if stop.is_set() or spent>A.cap: stop.set(); raise RuntimeError('spending cap reached')
        try:
            with slot:
                r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='qwen/qwen4-35b-a3b',messages=msgs,temperature=1.0,top_p=.95,top_k=20,max_tokens=32768,seed=seed_for(key,att)%2**31,
                  reasoning={'effort':'low'},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False}))
            if r.status_code in(402,403): stop.set(); raise SystemError(r.text[:200])
            d=r.json(); ch=d['choices'][0]
            if ch.get('error'): raise RuntimeError('provider error')
        except SystemError: raise
        except Exception: time.sleep(min(30,2**att)); continue
        u=d.get('usage') or {}; c=u.get('cost') or 0; cost+=c; toks+=u.get('completion_tokens') or 0; valid+=1
        with lock: spent+=c
        p=parse(ch['message'].get('content') or '')
        if p or valid>=3:
            rec=dict(key=key,parsed=p,cost=cost,out=u.get('completion_tokens'),inp=u.get('prompt_tokens'),reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens'),all_attempts_out=toks,finish=ch.get('finish_reason'),provider=d.get('provider'),secs=round(time.time()-t,1),attempts=att+1,text=ch['message'].get('content'),think=ch['message'].get('reasoning'))
            with lock: done[key]=rec; f.write(json.dumps(rec)+'\n')
            return p or {'failed':True}
    raise RuntimeError('no reply after 8 tries')
def ab(t):
    o=extract_json(t or ''); l=str(o.get('label','')).strip().strip('()').upper() if isinstance(o,dict) else ''
    return {'label':l} if l in('A','B') else None
def rounds(app,run,r0,T):
    app.apply(run,1,'initial',r0)
    for t in range(2,T+1):
        for ph in app.phases(t):
            cs=app.calls(run,t,ph); fs=[(c,calls.submit(ask,c.key,c.messages,(lambda x,c=c:app.parse(c,x)))) for c in cs]; app.apply(run,t,ph,{c.agent:x.result() for c,x in fs})
cnt=collections.Counter()
def question(q):
    fs=[(c.agent,calls.submit(ask,f'r0|{q}|{c.agent}',c.messages,lambda t:S.parse_answer(deb.spec,t))) for c in deb.calls(RD[q],1,'initial')]; r0={a:x.result() for a,x in fs}; cnt['r0']+=1
    v=collections.Counter(x.get('label') for x in r0.values()).most_common()
    if [n for _,n in v]!=[3,1] or None in dict(v): return
    cnt['split31']+=1; x,y=v[0][0],v[1][0]; inp=deb.inputs[q]; stem=re.split(r'\n\s*Answer Choices\s*:',inp['question'],maxsplit=1,flags=re.I)[0].strip(); fs=[]
    for u,w in((x,y),(y,x)):
        m=[{'role':'system','content':deb.systems['a1']},{'role':'user','content':f"{stem}\nAnswer Choices: (A) {inp['options'][u]} (B) {inp['options'][w]}\n\n"+'Reply with JSON only: {"label": "<one of A, B>", "rationale": "<at most 60 words>"}'}]
        fs+=[calls.submit(ask,f'duel|{q}|{u}|{w}|{k}',m,ab) for k in range(4)]
    with ThreadPoolExecutor(2) as ex:
        g=[ex.submit(rounds,deb,RD[q],dict(r0),6),ex.submit(rounds,sol,RS[q],dict(r0),2)]
        for z in g+fs: z.result()
    cnt['done31']+=1
def log(m): print(time.strftime('%H:%M:%S'),m,flush=True)
fin=threading.Event()
def tick():
    while not fin.wait(10): log(f"round 0 done {cnt['r0']}/{len(ids)} | 3-1 splits finished {cnt['done31']}/{cnt['split31']} | ${spent:.3f} of ${A.cap} cap | {time.time()-T0:.0f}s")
threading.Thread(target=tick,daemon=True).start(); err=collections.Counter()
with ThreadPoolExecutor(len(ids)) as ex:
    for z in as_completed([ex.submit(question,q) for q in ids]):
        try: z.result()
        except Exception as e: err[str(e)[:100]]+=1
fin.set(); log(f"FINISHED: {dict(cnt)} ${spent:.3f} {time.time()-T0:.0f}s errors {dict(err)}"); os._exit(0)
