"""Local first answers and debates, any question file, one model at a time. Same prompts as the Qwen runs plus a 100-word thinking note. Resumable.
usage: local.py MODEL TAG DATA QUESTIONS.json N_DEBATES   (4 agents; debates only on splits, up to 5 rounds, stop when unanimous)"""
import json,sys,os,time
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..')); sys.path.insert(0,ROOT); os.chdir(ROOT); HERE='experiments/family26_20261231/'
from steering_agents.panel.app import PanelApp
import httpx,threading,glob; from concurrent.futures import ThreadPoolExecutor
CAP=float(os.environ.get('BUDGET','.15'))  # with BUDGET set, only this run's own file counts
M,TAG,DATA,QF,ND=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]); DRY='--dry' in sys.argv; OUT=HERE+TAG+'.jsonl'
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=os.path.abspath(DATA); base['benchmark_spec']['labels']=sorted({json.loads(l)['gold'] for l in open(DATA)}); base.pop('protocol_specs',None); base['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]; base.pop('config_path',None)
app=PanelApp(base); R={r.item['id']:r for r in app.runs(None,1,0)}; Q=[q for q in json.load(open(QF)) if q in R]; LB=base['benchmark_spec']['labels']; AG=['a1','a2','a3','a4']; done={}
if os.path.exists(OUT):
    for l in open(OUT): r=json.loads(l); done[r['key']]=r
TAIL='\n\nBefore the JSON, think in at most 100 words. Then write the JSON on a new line.'; t0=time.time(); model=tok=None; f=None
def parse(t):
    i=t.rfind('{"label"'); i=t.rfind('{') if i<0 else i
    try: d=json.loads(t[i:t.rfind('}')+1]); return dict(label=d['label'],rationale=str(d.get('rationale') or '')[:600]) if d.get('label') in LB else None
    except Exception: return None
KEY=open(os.path.expanduser('~/.config/openrouter.key')).read().strip(); cl=httpx.Client(timeout=120,limits=httpx.Limits(max_connections=20),headers={'Authorization':'Bearer '+KEY}); lock=threading.Lock(); fly=0; WORST=.0006
spent=sum((json.loads(l).get('cost') or 0) for g in ([OUT] if 'BUDGET' in os.environ else glob.glob(HERE+'gemma_*.jsonl')) if os.path.exists(g) for l in open(g)); f=open(OUT,'a',buffering=1)
def one(j):
    global spent,fly
    k,m=j; ms=[dict(x) for x in m]; ms[-1]['content']+=TAIL; cost=0; d=None; x=''; pv=None
    for a in range(5):
        with lock:
            if spent+(fly+1)*WORST>CAP: break
            fly+=1
        c=0
        try:
            q=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model=M,messages=ms,temperature=1.0,top_p=.95,top_k=64,max_tokens=1000,reasoning={'enabled':False},usage={'include':True})); w=q.json(); c=float((w.get('usage') or {}).get('cost') or 0)
            if 'choices' in w: x=w['choices'][0]['message'].get('content') or ''; pv=w.get('provider'); d=parse(x)
            else: err[str(w.get('error',{}).get('code'))]=err.get(str(w.get('error',{}).get('code')),0)+1; time.sleep(2+3*a)
        except Exception as e: err[type(e).__name__]=err.get(type(e).__name__,0)+1; time.sleep(2+3*a)
        with lock: fly-=1; spent+=c; cost+=c
        if d: break
    with lock: done[k]=z=dict(key=k,parsed=d,text=x,cost=cost,tries=3,provider=pv,via='openrouter'); f.write(json.dumps(z)+'\n') if (d or x or cost) else None
err={}; pool=ThreadPoolExecutor(16)
def many(jobs):
    left=[j for j in jobs if not(j[0] in done and (done[j[0]]['parsed'] or done[j[0]]['tries']>=3))]
    if DRY: return {k:None for k,_ in jobs}
    list(pool.map(one,left)); return {k:done[k]['parsed'] for k,_ in jobs}
print(len(Q),'questions; answer keys',LB,flush=True); r0={}
W=[]
for a in AG:
    for q in Q: r=R[q]; r.state.clear(); W.append((f'r0|{q}|{a}',[c for c in app.calls(r,1,'initial') if c.agent==a][0].messages))
new=[w for w in W if w[0] not in done]
for z in range(0,len(new),40):
    many(new[z:z+40]); print(f'first answers {min(z+40,len(new))}/{len(new)}, {time.time()-t0:.0f}s, ${spent:.4f}',flush=True)
    if DRY: break
r0={tuple(k.split('|')[1:]):v for k,v in many(W).items()} if not DRY else {}
S=[q for q in Q if all(r0.get((q,a)) for a in AG) and len({r0[(q,a)]['label'] for a in AG})>1]; print('FIRST ANSWERS DONE;',len(S),'splits',flush=True)
def debate(q):
    cur={a:r0[(q,a)] for a in AG}; r=R[q]; r.state.clear(); app.apply(r,1,'initial',cur)
    for t in range(2,7):
        C=list(app.calls(r,t,'rev:debate')); o={}
        for c in C:
            k=f'{q}|{t}|{c.agent}'
            if not(k in done and done[k]['parsed']): one((k,c.messages))
            o[c.agent]=(done.get(k) or {}).get('parsed')
        if not all(o.values()): break
        app.apply(r,t,'rev:debate',o); cur=o
        if len({v['label'] for v in o.values()})==1: break
    print(f'{q}: '+' '.join(r0[(q,a)]['label'] for a in AG)+' -> '+' '.join(v['label'] for v in cur.values())+f'  ${spent:.4f} of ${CAP}  {time.time()-t0:.0f}s',flush=True)
if not DRY: list(ThreadPoolExecutor(12).map(debate,S[:ND]))
print(f'spent ${spent:.4f}, errors {err}',flush=True)
print('FINISHED',TAG,flush=True)
