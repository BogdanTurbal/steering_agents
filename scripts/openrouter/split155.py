"""Follow-up experiments on the split questions of the 400-question Qwen4 run (notes/experiments/).
  python scripts/openrouter/split155.py ARM [--limit N] [--cap USD]
ARM: debate | solo | labels  5 rounds from the SAME saved round 0 (vote, judge on ties)
     judge                   blind duel between the two most-voted answers (4 judgments per order), plus 4 fresh answers (control)
     free                    five free models, one answer per question (20 req/min, 1,000/day account limit)
Every reply is appended to experiments/split155_20261230/<ARM>.jsonl, so an interrupted run resumes."""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.panel.protocols import registry
from steering_agents.panel.protocols.builtins import DebateProtocol
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for

@registry.register('debate_labels')
class LabelsOnly(DebateProtocol):
    """Plain debate, but peers' rationales are hidden; an agent still sees its own."""
    def _peer_lines(self,ctx,t,agent,prev,peers_cfg,P,think_cfg):
        return super()._peer_lines(ctx,t,agent,prev,dict(peers_cfg,fields=['label']),P,think_cfg)

SRC='experiments/recognition_qwen4_20261230/'; OUT='experiments/split155_20261230/'
FREE=['nvidia/nemotron-3-ultra-550b-a55b:free','nvidia/nemotron-3.5-super-vl:free','nvidia/nemotron-3.5-lightning:free','z-ai/glm-5.3:free','google/gemma-4-31b-it:free']
ap=argparse.ArgumentParser(); ap.add_argument('arm',choices=['debate','solo','labels','judge','free']); ap.add_argument('--limit',type=int); ap.add_argument('--cap',type=float,default=1.3)
A=ap.parse_args()
KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip()
RUNS='results/deltaai/runs/'; q4=json.load(open(RUNS+'healthcare_r10_qwen4_low32k_20261217_150953/panel/panel_config.json'))
cfg=json.load(open(RUNS+'healthcare_vanilla_debate_20261218_005947/panel/panel_config.json'))
for c in (q4,cfg): c['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; c['agents']['n']=4; c.pop('protocol_specs',None)
proto={'debate':{'id':'debate','type':'debate'},'labels':{'id':'labels','type':'debate_labels'},
 'solo':{'id':'solo','type':'independent','prompts':{'close':'Verify your previous answer. In the rationale, write a short verification note that identifies the single most important point that affects correctness. Then give your final answer in the same required format.'}}}.get(A.arm,{'id':'debate','type':'debate'})
proto['orchestrator_policy']='on_tie'; cfg['protocols']=[proto]
app=PanelApp(cfg); R={r.item['id']:r for r in app.runs(None,1,0)}; app4=PanelApp(q4); R4={r.item['id']:r for r in app4.runs(None,1,0)}
r0={}
for l in open(SRC+'records.jsonl'):
    r=json.loads(l); s,q,a=(r['key'].split('|')+[None])[:3]
    if s=='r0' and r['parsed']: r0.setdefault(q,{})[a]=r['parsed']
ids=[q for q in json.load(open(SRC+'ids.json')) if len({x['label'] for x in r0[q].values()})>1]
assert len(ids)==155
for q in ids: assert [c.messages for c in app.calls(R[q],1,'initial')]==[c.messages for c in app4.calls(R4[q],1,'initial')]   # saved round 0 is valid for this config
ids=ids[:A.limit]; json.dump(ids,open(OUT+'ids.json','w')) if not A.limit else None
P=OUT+A.arm+('_smoke' if A.limit else '')+'.jsonl'; done={}
if os.path.exists(P):
    for l in open(P): r=json.loads(l); done[r['key']]=r
spent=sum(r['cost'] for r in done.values()); lock=threading.Lock(); f=open(P,'a',buffering=1); stop=threading.Event(); T0=time.time(); n_new=0; reqs=0
cl=httpx.Client(timeout=600,limits=httpx.Limits(max_connections=200),headers={'Authorization':'Bearer '+KEY})
slot=threading.Semaphore(120)
def log(m): print(time.strftime('%H:%M:%S'),m,flush=True)
def post(body):
    global reqs
    with lock: reqs+=1
    r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=body)
    try: d=r.json()
    except Exception: raise RuntimeError(f'{r.status_code} non-JSON')
    if r.status_code!=200 or 'choices' not in d or d['choices'][0].get('error'): raise RuntimeError(f"{r.status_code} {json.dumps(d)[:500]}")
    return d
def record(key,d,parsed,tries,cost,secs,toks,**kw):
    global n_new
    u=d.get('usage') or {}; ch=d['choices'][0]
    r=dict(key=key,parsed=parsed,cost=cost,out=u.get('completion_tokens'),inp=u.get('prompt_tokens'),reasoning_tokens=(u.get('completion_tokens_details') or {}).get('reasoning_tokens'),
      all_attempts_out=toks,finish=ch.get('finish_reason'),provider=d.get('provider'),model=d.get('model'),secs=round(secs,1),attempts=tries,text=ch['message'].get('content'),think=ch['message'].get('reasoning'),**kw)
    with lock: done[key]=r; f.write(json.dumps(r)+'\n'); n_new+=1
    return r
def qwen(key,msgs,parse):
    global spent
    if key in done: return done[key]['parsed'] or {'failed':True}
    cost=toks=0; d=None; t=time.time(); valid=0
    for att in range(8):
        if stop.is_set() or spent>A.cap: stop.set(); raise RuntimeError('spending cap reached')
        try:
            with slot: d=post(dict(model='qwen/qwen4-35b-a3b',messages=msgs,temperature=1.0,top_p=.95,top_k=20,max_tokens=32768,seed=seed_for(key,att)%2**31,
                reasoning={'effort':'low'},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False}))
        except Exception as e:
            if ' 402' in ' '+str(e)[:5] or '403 ' in str(e)[:5]: stop.set(); log('STOP '+str(e)[:200]); raise
            time.sleep(min(30,2**att)); continue
        u=d.get('usage') or {}; c=u.get('cost') or 0; cost+=c; toks+=u.get('completion_tokens') or 0; valid+=1
        with lock: spent+=c
        p=parse(d['choices'][0]['message'].get('content') or '')
        if p or valid>=3: record(key,d,p,att+1,cost,time.time()-t,toks); return p or {'failed':True}
    raise RuntimeError('no reply after 8 tries: '+key)
ans=lambda t:S.parse_answer(app.spec,t)
def ab(t):
    o=extract_json(t or ''); l=str(o.get('label','')).strip().strip('()').upper() if isinstance(o,dict) else ''
    return {'label':l} if l in('A','B') else None
def top2(q):
    c=collections.Counter(x['label'] for x in r0[q].values()); rng=random.Random('top2|'+q); j={l:rng.random() for l in sorted(c)}
    return sorted(c,key=lambda l:(-c[l],j[l]))[:2]
calls=ThreadPoolExecutor(620)
def debate_q(q):
    run=R[q]; app._runs[run.id]=run; app.apply(run,1,'initial',{a:r0[q][a] for a in app.agents})
    for t in range(2,app.T+1):
        for ph in app.phases(t):
            cs=app.calls(run,t,ph); fs=[(c,calls.submit(qwen,c.key,c.messages,(lambda x,c=c:app.parse(c,x)))) for c in cs]
            app.apply(run,t,ph,{c.agent:fu.result() for c,fu in fs})
def judge_q(q):
    x,y=top2(q); inp=app.inputs[q]; stem=re.split(r'\n\s*Answer Choices\s*:',inp['question'],maxsplit=1,flags=re.I)[0].strip(); fs=[]
    for od,(u,v) in enumerate(((x,y),(y,x))):
        m=[{'role':'system','content':app.systems['a1']},{'role':'user','content':f"{stem}\nAnswer Choices: (A) {inp['options'][u]} (B) {inp['options'][v]}\n\n"+'Reply with JSON only: {"label": "<one of A, B>", "rationale": "<at most 60 words>"}'}]
        fs+=[calls.submit(qwen,f'duel|{q}|{u}|{v}|{k}',m,ab) for k in range(4)]
    fs+=[calls.submit(qwen,f'fresh|{q}|{k}',app.calls(R[q],1,'initial')[0].messages,ans) for k in range(4)]
    for x in fs: x.result()
def main_paid():
    qdone=0; fn=judge_q if A.arm=='judge' else debate_q; total=len(ids); fin=threading.Event()
    def ticker():
        while not fin.wait(10): log(f'{A.arm}: questions finished {qdone}/{total} | replies {len(done)} | ${spent:.3f} of ${A.cap} cap | {time.time()-T0:.0f}s')
    threading.Thread(target=ticker,daemon=True).start(); errs=collections.Counter()
    with ThreadPoolExecutor(total) as ex:
        from concurrent.futures import as_completed
        for fu in as_completed([ex.submit(fn,q) for q in ids]):
            try: fu.result(); qdone+=1
            except Exception as e: errs[str(e)[:120]]+=1
    fin.set(); log(f'{A.arm} FINISHED: {qdone}/{total} questions, {len(done)} replies, ${spent:.3f}, {time.time()-T0:.0f}s, unparsable {sum(r["parsed"] is None for r in done.values())}, errors {dict(errs)}')
def main_free():
    cool={m:0 for m in FREE}; back={m:30 for m in FREE}; bad=collections.Counter(); todo=[(q,m) for q in ids for m in FREE if f'{m}|{q}' not in done]
    last=[0.]; pool=ThreadPoolExecutor(40); busy=set(); mu=threading.Lock(); lim=len(ids)*len(FREE)
    def one(q,m):
        k=f'{m}|{q}'; t=time.time()
        try:
            d=post(dict(model=m,messages=app.calls(R[q],1,'initial')[0].messages,max_tokens=30000,reasoning={'enabled':True},usage={'include':True}))
            p=ans(d['choices'][0]['message'].get('content') or '')
            with mu: back[m]=30
            if p or bad[k]>=1: record(k,d,p,bad[k]+1,(d.get('usage') or {}).get('cost') or 0,time.time()-t,None)
            else:
                bad[k]+=1; todo.append((q,m))
        except Exception as e:
            s=str(e)
            with mu:
                todo.append((q,m))
                if time.time()>cool[m]: cool[m]=time.time()+back[m]; back[m]=min(600,back[m]*2); log(f'{m} paused {cool[m]-time.time():.0f}s: '+re.sub(r'\s+',' ',s)[:110])
            if 'per-day' in s or 'per day' in s: stop.set(); log('daily free limit reached; rerun the same command tomorrow to resume')
        finally:
            with mu: busy.discard((q,m))
    tick=time.time(); hard=time.time()+3*3600
    while (todo or busy) and not stop.is_set() and reqs<930 and time.time()<hard:
        with mu:
            now=time.time(); load=collections.Counter(m for _,m in busy)
            j=next((x for x in todo if cool[x[1]]<now and load[x[1]]<(8 if back[x[1]]==30 else 1)),None)
            if j: todo.remove(j); busy.add(j)
        if j: pool.submit(one,*j); time.sleep(3.4)
        else: time.sleep(1)
        if time.time()-tick>20: tick=time.time(); c=collections.Counter(k.split('|')[0].split('/')[1] for k in done); log(f'{len(done)}/{lim} answers | requests {reqs}/930 | '+' '.join(f"{m.split('/')[1][:20]}:{c[m.split('/')[1]]}" for m in FREE))
    pool.shutdown(wait=not stop.is_set()); log(f'free FINISHED: {len(done)}/{lim} answers, {reqs} requests, {time.time()-T0:.0f}s')
(main_free if A.arm=='free' else main_paid)(); os._exit(0)
