"""First answers of a local model from another family, same prompt as the Qwen runs. Resumable; a pause after every answer keeps the Mac quiet. usage: ask.py MODEL TAG N_AGENTS [LIMIT]"""
import json,sys,os,time,random
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..')); sys.path.insert(0,ROOT); os.chdir(ROOT)
from steering_agents.panel.app import PanelApp
from mlx_lm import load,generate; from mlx_lm.sample_utils import make_sampler; import mlx.core as mx
M,TAG,NA=sys.argv[1],sys.argv[2],int(sys.argv[3]); LIM=int(sys.argv[4]) if len(sys.argv)>4 else 10**9; OUT=f'experiments/family26_20261231/{TAG}.jsonl'
base=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); base['benchmark_spec']['data']=ROOT+'/data/demian/healthcare/data.jsonl'; base.pop('protocol_specs',None); base['protocols']=[{'id':'debate','type':'debate','orchestrator_policy':'on_tie'}]
app=PanelApp(base); R={r.item['id']:r for r in app.runs(None,1,0)}; Q=json.load(open('experiments/family26_20261231/questions.json')); done={json.loads(l)['key'] for l in open(OUT)} if os.path.exists(OUT) else set()
model,tok=load(M); f=open(OUT,'a',buffering=1); t0=time.time(); n=0; jobs=[(q,a) for a in range(1,NA+1) for q in Q if f'r0|{q}|a{a}' not in done][:LIM]; print(len(jobs),'answers to collect',flush=True)
for q,a in jobs:
    r=R[q]; r.state.clear(); c=[c for c in app.calls(r,1,'initial') if c.agent==f'a{a}'][0]; msgs=[dict(m) for m in c.messages]; msgs[-1]['content']+='\n\nBefore the JSON, think in at most 100 words. Then write the JSON on a new line.'; kw=dict(tokenize=False,add_generation_prompt=True)
    try: p=tok.apply_chat_template(msgs,enable_thinking=False,reasoning_effort='low',**kw)
    except Exception: p=tok.apply_chat_template([{'role':'user','content':'\n\n'.join(m['content'] for m in msgs)}],**kw)
    mx.random.seed(int(''.join(x for x in q if x.isdigit()))*10+a); t=time.time(); txt=generate(model,tok,prompt=tok.encode(p,add_special_tokens=False),max_tokens=1200,sampler=make_sampler(temp=1.0,top_p=.95,top_k=64)); s=time.time()-t; lab=None
    i=txt.rfind('{"label"'); i=txt.rfind('{') if i<0 else i
    try: lab=json.loads(txt[i:txt.rfind('}')+1]).get('label')
    except Exception: pass
    f.write(json.dumps(dict(key=f'r0|{q}|a{a}',parsed={'label':lab} if lab else None,text=txt,secs=round(s,1),out=len(tok.encode(txt))))+'\n'); n+=1; print(f'{n}/{len(jobs)} {q} a{a} -> {lab} ({s:.1f}s, {len(tok.encode(txt))} tokens) {time.time()-t0:.0f}s',flush=True); time.sleep(min(3,.35*s))
print('FINISHED',flush=True)
