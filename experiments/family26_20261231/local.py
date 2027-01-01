"""Local first answers and debates, any question file, one model at a time. Same prompts as the Qwen runs plus a 100-word thinking note. Resumable.
usage: local.py MODEL TAG DATA QUESTIONS.json N_DEBATES   (4 agents; debates only on splits, up to 5 rounds, stop when unanimous)"""
import json,sys,os,time
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..')); sys.path.insert(0,ROOT); os.chdir(ROOT); HERE='experiments/family26_20261231/'
from steering_agents.panel.app import PanelApp
from mlx_lm import load,generate; from mlx_lm.sample_utils import make_sampler; import mlx.core as mx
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
import zlib; from mlx_lm import batch_generate
BS=8
def many(jobs):
    """jobs: list of (key, messages); four or more answers at once, up to 3 tries each"""
    global model,tok,f
    left=[j for j in jobs if not(j[0] in done and (done[j[0]]['parsed'] or done[j[0]]['tries']>=3))]
    if DRY: [print(k,'\n',(m[-1]['content']+TAIL)[-900:]) for k,m in left[:1]]; return {k:None for k,_ in jobs}
    for a in range(3):
        todo=[j for j in left if not(done.get(j[0]) or {}).get('parsed')]
        for z in range(0,len(todo),BS):
            if model is None: model,tok=load(M); f=open(OUT,'a',buffering=1)
            B=todo[z:z+BS]; P=[]
            for k,m in B:
                ms=[dict(x) for x in m]; ms[-1]['content']+=TAIL; kw=dict(tokenize=False,add_generation_prompt=True,enable_thinking=False,reasoning_effort='low')
                try: p=tok.apply_chat_template(ms,**kw)
                except Exception: p=tok.apply_chat_template([dict(role='user',content='\n\n'.join(x['content'] for x in ms))],**kw)
                P.append(tok.encode(p,add_special_tokens=False))
            mx.random.seed(zlib.crc32(f'{TAG}|{B[0][0]}|{a}'.encode())); t=time.time(); X=batch_generate(model,tok,P,max_tokens=1000,sampler=make_sampler(temp=1.0,top_p=.95,top_k=64)).texts; s=time.time()-t
            for (k,_),x in zip(B,X): done[k]=r=dict(key=k,parsed=parse(x),text=x,secs=round(s/len(B),1),tries=a+1); f.write(json.dumps(r)+'\n')
            time.sleep(min(3,.2*s))
    return {k:done[k]['parsed'] for k,_ in jobs}
print(len(Q),'questions; answer keys',LB,flush=True); r0={}
W=[]
for a in AG:
    for q in Q: r=R[q]; r.state.clear(); W.append((f'r0|{q}|{a}',[c for c in app.calls(r,1,'initial') if c.agent==a][0].messages))
new=[w for w in W if w[0] not in done]
for z in range(0,len(new),40):
    many(new[z:z+40]); print(f'first answers {min(z+40,len(new))}/{len(new)}, {time.time()-t0:.0f}s',flush=True)
    if DRY: break
r0={tuple(k.split('|')[1:]):v for k,v in many(W).items()} if not DRY else {}
S=[q for q in Q if all(r0.get((q,a)) for a in AG) and len({r0[(q,a)]['label'] for a in AG})>1]; print('FIRST ANSWERS DONE;',len(S),'splits',flush=True)
for i,q in enumerate(S[:ND]):
    r=R[q]; r.state.clear(); cur={a:r0[(q,a)] for a in AG}; app.apply(r,1,'initial',cur)
    for t in range(2,7):
        C=list(app.calls(r,t,'rev:debate')); o=many([(f'{q}|{t}|{c.agent}',c.messages) for c in C]); n={c.agent:o[f'{q}|{t}|{c.agent}'] for c in C}
        if not all(n.values()): break
        app.apply(r,t,'rev:debate',n); cur=n
        if len({v['label'] for v in n.values()})==1: break
    print(f'debate {i+1}/{min(ND,len(S))} {q}: '+' '.join(r0[(q,a)]['label'] for a in AG)+' -> '+' '.join(v['label'] for v in cur.values())+f'  {time.time()-t0:.0f}s',flush=True)
print('FINISHED',TAG,flush=True)
