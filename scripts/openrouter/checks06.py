"""Two better checks for 3-1 splits whose lone agent holds firm. Plan: notes/experiments/06_better_checks_firm_lone.md.
Hard cap: a call starts only if spent + worst case of everything in flight stays under --cap. Resumable."""
import argparse,collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
ap=argparse.ArgumentParser(); ap.add_argument('--cap',type=float,default=.15); ap.add_argument('--dry',action='store_true'); A=ap.parse_args()
OUT='experiments/checks06_20261230/'; WORST=.0045
load=lambda p:{r['key']:r for r in map(json.loads,open(p))} if os.path.exists(p) else {}
gold={}
for l in open('data/demian/healthcare/data.jsonl'): x=json.loads(l); gold[str(x['id'])]=str(x['gold'])
E='experiments/'; SRC={'old':(load(E+'recognition_qwen4_20261230/records.jsonl'),load(E+'split155_20261230/solo.jsonl'),load(E+'split155_20261230/judge.jsonl')),'fresh':(load(E+'confirm31_20261230/records.jsonl'),)*3}
lab=lambda R,k:((R.get(k) or {}).get('parsed') or {}).get('label')
items=[]
for src,(R0,SO,JU) in SRC.items():
    for q in sorted({k.split('|')[1] for k in R0 if k.startswith('r0|')}):
        l0=[lab(R0,f'r0|{q}|a{i}') for i in range(1,5)]
        if None in l0: continue
        c=collections.Counter(l0).most_common()
        if [n for _,n in c]!=[3,1]: continue
        a,b=c[0][0],c[1][0]; i=l0.index(b)+1
        if lab(SO,f'{q}#t0|2|rev:solo|a{i}')!=b or gold[q] not in(a,b): continue
        P=[({'A':u,'B':v}.get(lab(JU,f'duel|{q}|{u}|{v}|{k}'))) for u,v in((a,b),(b,a)) for k in range(4)]
        if any(f'duel|{q}|{u}|{v}|{k}' not in JU for u,v in((a,b),(b,a)) for k in range(4)): continue
        m=random.Random(q).choice([j for j in range(1,5) if l0[j-1]==a]); arg={a:R0[f'r0|{q}|a{m}']['parsed'].get('rationale',''),b:R0[f'r0|{q}|a{i}']['parsed'].get('rationale','')}
        items.append(dict(q=q,src=src,a=a,b=b,gold=gold[q],plain=P,arg=arg))
json.dump(items,open(OUT+'items.json','w'))
cfg=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); cfg['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; cfg.pop('protocol_specs',None); cfg['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]
app=PanelApp(cfg); app.runs(None,1,0); SYS=app.systems['a1']
def msgs(arm,it,u,v):
    inp=app.inputs[it['q']]; o=inp['options']; s=re.split(r'\n\s*Answer Choices\s*:',inp['question'],maxsplit=1,flags=re.I)[0].strip()+f"\nAnswer Choices: (A) {o[u]} (B) {o[v]}\n\n"
    if arm=='ruleout': s+='For each option, name the single finding in the question that argues most strongly against it. Then choose the option whose contrary finding is easier to explain away.\n\nReply with JSON only: {"against_A": "<at most 25 words>", "against_B": "<at most 25 words>", "label": "<one of A, B>"}'
    else: s+=f"One argument for (A): {it['arg'][u]}\n\nOne argument for (B): {it['arg'][v]}\n\n"+'The arguments may contain mistakes. Check them against the question before you choose.\n\nReply with JSON only: {"label": "<one of A, B>", "rationale": "<at most 60 words>"}'
    return [{'role':'system','content':SYS},{'role':'user','content':s}]
random.Random(6).shuffle(items); jobs=[(f"{arm}|{it['q']}|{u}|{v}",arm,it,u,v) for it in items for arm in('ruleout','args') for u,v in((it['a'],it['b']),(it['b'],it['a']))]
print(len(items),'questions',collections.Counter(i['src'] for i in items),'lone right',sum(i['gold']==i['b'] for i in items),len(jobs),'calls',flush=True)
if A.dry:
    for arm in('ruleout','args'): print('-----',arm); print(msgs(arm,items[0],items[0]['a'],items[0]['b'])[1]['content'])
    sys.stdout.flush(); os._exit(0)
P=OUT+'records.jsonl'; done=load(P); spent=sum(r['cost'] for r in done.values()); fly=0; cv=threading.Condition(); f=open(P,'a',buffering=1); T0=time.time(); skipped=0; lost=0
cl=httpx.Client(timeout=900,limits=httpx.Limits(max_connections=60),headers={'Authorization':'Bearer '+open(os.path.expanduser('~/.config/openrouter.key')).read().strip()})
def one(j):
    global spent,fly,skipped,lost
    key,arm,it,u,v=j
    if key in done: return
    for att in range(6):
        with cv:
            while spent+(fly+1)*WORST>A.cap and fly: cv.wait()
            if spent+(fly+1)*WORST>A.cap: skipped+=1; return
            fly+=1
        c=0; rec=None
        try:
            r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='qwen/qwen4-35b-a3b',messages=msgs(arm,it,u,v),temperature=1.0,top_p=.95,top_k=20,max_tokens=32768,seed=seed_for(key,att)%2**31,reasoning={'effort':'low'},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False}))
            if r.status_code==200:
                d=r.json(); w=d.get('usage') or {}; c=w.get('cost') or 0; ch=d['choices'][0]
                if not ch.get('error'):
                    o=extract_json(ch['message'].get('content') or ''); l=str(o.get('label','')).strip().strip('()').upper() if isinstance(o,dict) else ''
                    rec=dict(key=key,parsed={'label':l} if l in('A','B') else None,cost=c,out=w.get('completion_tokens'),inp=w.get('prompt_tokens'),finish=ch.get('finish_reason'),provider=d.get('provider'),text=ch['message'].get('content'),think=ch['message'].get('reasoning'))
        except httpx.TimeoutException: c=WORST; lost+=1   # may still be billed
        except Exception: pass
        with cv:
            fly-=1; spent+=c
            if rec: done[key]=rec; f.write(json.dumps(rec)+'\n')
            cv.notify_all()
        if rec: return
        time.sleep(min(20,2**att))
def tick():
    while True: time.sleep(10); print(time.strftime('%H:%M:%S'),f'{len(done)}/{len(jobs)} answers | ${spent:.4f} of ${A.cap} hard cap | {fly} running | {time.time()-T0:.0f}s',flush=True)
threading.Thread(target=tick,daemon=True).start()
with ThreadPoolExecutor(40) as ex: list(ex.map(one,jobs))
print('FINISHED',len(done),'of',len(jobs),f'${spent:.4f} skipped {skipped} timeouts {lost} {time.time()-T0:.0f}s',flush=True); os._exit(0)
