"""Recognition test: fresh Qwen4 agent, gold vs strongest wrong round-0 answer, blind, both orders. Resumable.
python run.py N_ITEMS   (stages: r0 = 4 independent answers per question; pair = 4 judgments per order)"""
import collections,json,os,random,re,sys,threading,time
from concurrent.futures import ThreadPoolExecutor,as_completed,wait,FIRST_COMPLETED
import httpx
ROOT=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.jsonio import extract_json
from steering_agents.mas import seed_for
HERE=os.path.dirname(os.path.abspath(__file__)); N=int(sys.argv[1]); CAP=3.0
KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip()
PROVIDER=os.environ.get('PROVIDER','wafer/fp8')
cfg=json.load(open('results/deltaai/runs/healthcare_r10_qwen4_low32k_20261217_150953/panel/panel_config.json'))
cfg['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; cfg['agents']['n']=4
cons=json.load(open('results/deltaai/runs/healthcare_qwen38_profile_20261218_005945/profile/construction.json'))['construction_ids']
app=PanelApp(cfg); allruns=app.runs(None,1,0)
test={r.item['id'] for r in allruns[:100]}; cs=set(map(str,cons)); assert not test&cs
byid={r.item['id']:r for r in allruns}
rest=[r.item['id'] for r in allruns if r.item['id'] not in test|cs]; random.Random('recognition').shuffle(rest)
ids=(list(map(str,cons))+rest[:200])[:N]; json.dump(ids,open(HERE+'/ids.json','w'))
P=HERE+'/records.jsonl'; done={}
if os.path.exists(P):
    for l in open(P): r=json.loads(l); done[r['key']]=r
spent=sum(r['cost'] for r in done.values()); lock=threading.Lock()
cl=httpx.Client(timeout=600,limits=httpx.Limits(max_connections=260),headers={'Authorization':'Bearer '+KEY})
def one(key,msgs,parse):
    global spent
    cost=0;t0=time.time();err=None
    for att in range(5):
        if spent>CAP: raise SystemExit('cost cap')
        try:
            r=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model='qwen/qwen4-35b-a3b',messages=msgs,temperature=1.0,top_p=.95,top_k=20,
              max_tokens=32768,seed=seed_for(key,att)%2**31,reasoning={'effort':'low'},usage={'include':True},provider={'order':[PROVIDER],'allow_fallbacks':False}))
            d=r.json()
            if r.status_code!=200 or 'choices' not in d: raise RuntimeError(f"{r.status_code} {str(d)[:200]}")
        except Exception as e: err=str(e)[:250]; time.sleep(2**att); continue
        u=d.get('usage') or {}; c=u.get('cost') or 0; cost+=c
        with lock: spent+=c
        ch=d['choices'][0]; txt=ch['message'].get('content') or ''; p=parse(txt)
        if p: break
        err='unparsable '+str(ch.get('finish_reason'))
    else: return dict(key=key,parsed=None,cost=cost,err=err)
    return dict(key=key,parsed=p,cost=cost,out=u.get('completion_tokens'),inp=u.get('prompt_tokens'),provider=d.get('provider'),secs=round(time.time()-t0,1),
        text=txt,think=ch['message'].get('reasoning'),attempts=att+1)
def r0jobs(q): return [(f'r0|{q}|{c.agent}',c.messages,lambda t:S.parse_answer(app.spec,t)) for c in app.calls(byid[q],1,'initial')]
def pair(q):
    g=byid[q].item['gold']; v=[(done[f'r0|{q}|a{i}'].get('parsed') or {}).get('label') for i in range(1,5)]
    c=collections.Counter(x for x in v if x); w=[(n,x) for x,n in c.items() if x!=g]
    if not c[g] or not w: return None
    m=max(n for n,_ in w); wl=random.Random(q).choice(sorted(x for n,x in w if n==m)); return g,wl,c[g],m
def pparse(t):
    o=extract_json(t or ''); l=str((o or {}).get('label','')).strip().strip('()').upper() if isinstance(o,dict) else ''
    return {'label':l} if l in('A','B') else None
pairs={}
def pairjobs(q):
    p=pair(q)
    if not p: return []
    pairs[q]=p; inp=app.inputs[q]; stem=re.split(r'\n\s*Answer Choices\s*:',inp['question'],maxsplit=1,flags=re.I)[0].strip(); out=[]
    for od in (0,1):
        x=(p[0],p[1]) if od==0 else (p[1],p[0])
        u=f"{stem}\nAnswer Choices: (A) {inp['options'][x[0]]} (B) {inp['options'][x[1]]}\n\n"+'Reply with JSON only: {"label": "<one of A, B>", "rationale": "<at most 60 words>"}'
        for k in range(4): out.append((f'pair|{q}|{od}|{k}',[{'role':'system','content':app.systems['a1']},{'role':'user','content':u}],pparse))
    return out
todo=lambda js:[j for j in js if done.get(j[0],{}).get('parsed') is None]
t0=time.time(); n=0
with open(P,'a',buffering=1) as f, ThreadPoolExecutor(250) as ex:
    futs=set(); left={}
    for q in ids:
        js=todo(r0jobs(q)); left[q]=len(js)
        futs|={ex.submit(one,*j) for j in (js or todo(pairjobs(q)))}
    while futs:
        ready,futs=wait(futs,return_when=FIRST_COMPLETED)
        for fu in ready:
            r=fu.result(); done[r['key']]=r; f.write(json.dumps(r)+'\n'); n+=1
            if n%400==0: print(n,f'${spent:.3f} {time.time()-t0:.0f}s',flush=True)
            st,q=r['key'].split('|')[:2]
            if st=='r0':
                left[q]-=1
                if left[q]==0: futs|={ex.submit(one,*j) for j in todo(pairjobs(q))}
print('done',n,f'${spent:.3f} {time.time()-t0:.0f}s')
json.dump(pairs,open(HERE+'/pairs.json','w'))
fail=[r for k,r in done.items() if r['parsed'] is None]; print('failed',len(fail),[r['err'] for r in fail[:3]])
ok=[r for r in done.values() if r['parsed']]; print('providers',collections.Counter(r['provider'] for r in ok),'mean out',sum(r['out'] for r in ok)/len(ok),'secs max',max(r['secs'] for r in ok))
print('pairs',len(pairs),'r0 acc',sum((done[f'r0|{q}|a{i}'].get('parsed') or {}).get('label')==byid[q].item['gold'] for q in ids for i in range(1,5))/4/len(ids))
