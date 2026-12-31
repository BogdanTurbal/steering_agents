"""Nemotron 3 Ultra (free endpoint) as blind checker on the questions of experiment 06. Plan: notes/experiments/07_other_model_checker.md. Resumable."""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--cap',type=float,default=.15); ap.add_argument('--dry',action='store_true'); A=ap.parse_args()
OUT='experiments/checks07_20261230/'; WORST=.0045
load=lambda p:{r['key']:r for r in map(json.loads,open(p))} if os.path.exists(p) else {}
gold={}
for l in open('data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
items=json.load(open(OUT+'items.json'))
cfg=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); cfg['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; cfg.pop('protocol_specs',None); cfg['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]
app=PanelApp(cfg); app.runs(None,1,0); SYS=app.systems['a1']
def msgs(arm,it,u,v):
    inp=app.inputs[it['q']]; o=inp['options']; s=re.split(r'\n\s*Answer Choices\s*:',inp['question'],maxsplit=1,flags=re.I)[0].strip()+f"\nAnswer Choices: (A) {o[u]} (B) {o[v]}\n\n"
    s+='Reply with JSON only: {"label": "<one of A, B>", "rationale": "<at most 60 words>"}'
    return [{'role':'system','content':SYS},{'role':'user','content':s}]
random.Random(6).shuffle(items); jobs=[(f"{arm}|{it['q']}|{u}|{v}",arm,it,u,v) for it in items for arm in('ultra',) for u,v in((it['a'],it['b']),(it['b'],it['a']))]
print(len(items),'questions',collections.Counter(i['src'] for i in items),'lone right',sum(i['gold']==i['b'] for i in items),len(jobs),'calls',flush=True)
if A.dry:
    for arm in('ultra',): print('-----',arm); print(msgs(arm,items[0],items[0]['a'],items[0]['b'])[1]['content'])
    sys.stdout.flush(); os._exit(0)
MODEL='nvidia/nemotron-3-ultra-550b-a55b:free'; assert MODEL.endswith(':free')
P=OUT+'records.jsonl'; done=load(P); stop=threading.Event(); lk=threading.Lock(); f=open(P,'a',buffering=1); T0=time.time(); nxt=[time.time()]; reqs=0; last=''
cl=httpx.Client(timeout=600,headers={'Authorization':'Bearer '+open(os.path.expanduser('~/.config/openrouter.key')).read().strip()})
def gate():   # at most 18 requests a minute
    global reqs
    with lk: t=max(nxt[0],time.time()); nxt[0]=t+3.35; reqs+=1
    time.sleep(max(0,t-time.time()))
def one(j):
    global last
    key,arm,it,u,v=j
    if key in done: return
    for att in range(6):
        if stop.is_set(): return
        gate()
        if stop.is_set(): return
        try:
            r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model=MODEL,messages=msgs(arm,it,u,v),max_tokens=32768,usage={'include':True})); d=r.json()
            if r.status_code!=200 or 'choices' not in d:
                last=r.text[:160]
                if 'per-day' in r.text or 'per day' in r.text: stop.set(); return
                time.sleep(min(60,5*2**att)); continue
            ch=d['choices'][0]; w=d.get('usage') or {}
            if (w.get('cost') or 0)>0: stop.set(); last='STOPPED: endpoint charged money'
            if ch.get('error'): continue
            o=extract_json(ch['message'].get('content') or ''); l=str(o.get('label','')).strip().strip('()').upper() if isinstance(o,dict) else ''
            rec=dict(key=key,parsed={'label':l} if l in('A','B') else None,cost=w.get('cost') or 0,out=w.get('completion_tokens'),inp=w.get('prompt_tokens'),finish=ch.get('finish_reason'),provider=d.get('provider'),text=ch['message'].get('content'),think=ch['message'].get('reasoning'))
            with lk: done[key]=rec; f.write(json.dumps(rec)+'\n')
            return
        except Exception as e: last=repr(e)[:160]; time.sleep(min(60,5*2**att))
def tick():
    while True: time.sleep(10); print(time.strftime('%H:%M:%S'),f'{len(done)}/{len(jobs)} answers | {reqs} requests | free | {time.time()-T0:.0f}s {last}',flush=True)
threading.Thread(target=tick,daemon=True).start()
with ThreadPoolExecutor(24) as ex: list(ex.map(one,jobs))
print('FINISHED',len(done),'of',len(jobs),f"${sum(r['cost'] for r in done.values()):.4f} {time.time()-T0:.0f}s {last}",flush=True); os._exit(0)
