"""Small paid tests with Gemma on OpenRouter. usage: paid34.py look|recheck|showfirm [--dry]. Every mode has its own file and a hard stop at $0.15. Resumable."""
import json,sys,os,time,threading,re,collections,contextlib,io
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../..')); sys.path.insert(0,ROOT); HERE=ROOT+'/experiments/beyond34_20261231/'; FAM=ROOT+'/experiments/family26_20261231/'
import httpx,numpy as np; from concurrent.futures import ThreadPoolExecutor
MODE=sys.argv[1]; DRY='--dry' in sys.argv; CAP=.15; OUT=HERE+f'paid_{MODE}.jsonl'; M='google/gemma-4-26b-a4b-it'; AG=['a1','a2','a3','a4']
TAIL='\n\nBefore the JSON, think in at most 100 words. Then write the JSON on a new line.'
CLOSE='Verify your previous answer. In the rationale, write a short verification note that identifies the single most important point that affects correctness. Then give your final answer in the same required format.'
def rd(fs):
    d=collections.defaultdict(dict)
    for f in fs:
        for l in open(f):
            z=json.loads(l); k=z['key'].split('|')
            if k[0]=='r0' and z['parsed']: d[k[1]][k[2]]=z['parsed']
    return {q:v for q,v in d.items() if len(v)==4}
MQ=rd([FAM+'gemma_medqa.jsonl',FAM+'gemma_medqa2.jsonl']); MX=rd([FAM+'gemma_mx.jsonl']); FILES=dict(medqa=FAM+'medqa.jsonl',ours=ROOT+'/data/demian/healthcare/data.jsonl'); PAN=dict(medqa=MQ,ours=MX)
gold={s:{str(j['id']):str(j['gold']) for j in map(json.loads,open(f))} for s,f in FILES.items()}
def app(p,s):
    from steering_agents.panel.app import PanelApp
    os.chdir(ROOT); b=json.load(open('results/deltaai/runs/healthcare_vanilla_debate_20261218_005947/panel/panel_config.json')); b['benchmark_spec']['data']=FILES[s]; b['benchmark_spec']['labels']=sorted(set(gold[s].values())); b.pop('protocol_specs',None); b.pop('config_path',None); b['protocols']=[p]; a=PanelApp(b); return a,{r.item['id']:r for r in a.runs(None,1,0)}
def parse(t,LB):
    i=t.rfind('{"label"'); i=t.rfind('{') if i<0 else i
    try: d=json.loads(t[i:t.rfind('}')+1]); return dict(label=d['label'],rationale=str(d.get('rationale') or '')[:600]) if d.get('label') in LB else None
    except Exception: return None
done={}
if os.path.exists(OUT):
    for l in open(OUT): r=json.loads(l); done[r['key']]=r
spent=sum(r.get('cost') or 0 for r in done.values()); fly=0; lock=threading.Lock(); err=collections.Counter(); t0=time.time(); f=open(OUT,'a',buffering=1) if not DRY else None
cl=httpx.Client(timeout=45,limits=httpx.Limits(max_connections=40),headers={'Authorization':'Bearer '+open(os.path.expanduser('~/.config/openrouter.key')).read().strip()})
def ask(k,ms,s):
    global spent,fly
    if k in done and done[k]['parsed']: return done[k]['parsed']
    ms=[dict(x) for x in ms]; ms[-1]['content']+=TAIL; cost=0; d=None; x=''; LB=set(gold[s].values())
    for a in range(5):
        with lock:
            if spent+(fly+1)*.0006>CAP: err['cap']+=1; break
            fly+=1
        c=0
        try:
            w=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model=M,messages=ms,temperature=1.0,top_p=.95,top_k=64,max_tokens=1000,reasoning={'enabled':False},usage={'include':True})).json(); c=float((w.get('usage') or {}).get('cost') or 0)
            if 'choices' in w: x=w['choices'][0]['message'].get('content') or ''; d=parse(x,LB)
            else: err[str((w.get('error') or {}).get('code'))]+=1; time.sleep(1+2*a)
        except Exception as e: err[type(e).__name__]+=1; time.sleep(1+a)
        with lock: fly-=1; spent+=c; cost+=c
        if d: break
    with lock:
        done[k]=z=dict(key=k,parsed=d,text=x,cost=cost)
        if d or cost: f.write(json.dumps(z)+'\n')
        if len(done)%50==0: print(f'{len(done)} answers, {time.time()-t0:.0f}s, ${spent:.4f} of ${CAP}',flush=True)
    return d
def split(v): return len({x['label'] for x in v.values()})>1
rng=np.random.default_rng(34); jobs=[]
if MODE=='look':
    pf=HERE+'look_items.json'
    if not os.path.exists(pf):
        os.chdir(HERE); av=sys.argv; sys.argv=['x','none']
        with contextlib.redirect_stdout(io.StringIO()): exec(open('look.py').read().split("F='../family26")[0])
        sys.argv=av; I=[]
        for s,(nb,no) in dict(medqa=(80,80),ours=(45,35)).items():
            P=PAN[s]; un=sorted(q for q in P if not split(P[q])); bad=[q for q in un if P[q]['a1']['label']!=gold[s][q]]; ok=[q for q in un if P[q]['a1']['label']==gold[s][q]]; J=rows(FILES[s],un)
            for q in [*np.random.default_rng(34).permutation(bad)[:nb],*np.random.default_rng(35).permutation(ok)[:no]]:
                stem,O=options(J[q]['input']); a,am=sc(stem); ps=list(np.argsort(-a)[:2]); c=[]
                for o in O.values(): b,bm=sc(o); z=a/a.max()+b/bm; i=int(z.argmax()); c.append((float(z[i]),i))
                for _,i in sorted(c,reverse=True):
                    if i not in ps and len(ps)<6: ps.append(i)
                I.append(dict(s=s,q=str(q),panel=P[q]['a1']['label'],gold=gold[s][q],p=[T[i][:1100] for i in ps]))
        json.dump(I,open(pf,'w'))
    I=json.load(open(pf)); print(collections.Counter((x['s'],x['panel']==x['gold']) for x in I)); A={s:app({'id':'debate','type':'debate','orchestrator_policy':'on_tie'},s) for s in FILES}
    for s in FILES:
        X=[x for x in I if x['s']==s]
        for i,x in enumerate(X):
            r=A[s][1][x['q']]; r.state.clear(); m=[c for c in A[s][0].calls(r,1,'initial')][0].messages
            for arm,p in(('related',x['p']),('unrelated',X[(i+len(X)//2)%len(X)]['p'])):
                mm=[dict(z) for z in m]; mm[-1]['content']='Passages from medical textbooks. They may or may not help.\n\n'+'\n\n'.join(f'[{j+1}] {t}' for j,t in enumerate(p))+'\n\nQuestion:\n'+mm[-1]['content']
                for n in(0,1): jobs.append((n,f'{arm}|{s}|{x["q"]}|{n}',mm,s))
    jobs=[(k,m,s) for _,k,m,s in sorted(jobs,key=lambda z:z[0])]
elif MODE=='recheck':
    for s in('medqa','ours'):
        a,R=app({'id':'solo','type':'independent','orchestrator_policy':'never','prompts':{'close':CLOSE}},s)
        for q,v in PAN[s].items():
            if split(v): r=R[q]; r.state.clear(); a.apply(r,1,'initial',v); jobs+=[(f'{s}|{q}|{c.agent}',c.messages,s) for c in a.calls(r,2,'rev:solo')]
elif MODE=='recheck2':
    for s in('medqa','ours'):
        a,R=app({'id':'solo','type':'independent','orchestrator_policy':'never','prompts':{'close':CLOSE}},s)
        for q,v in PAN[s].items():
            if sorted(collections.Counter(x['label'] for x in v.values()).values())!=[1,3]: continue
            r=R[q]; r.state.clear(); a.apply(r,1,'initial',v)
            for c in a.calls(r,2,'rev:solo'): jobs+=[(f'{s}|{q}|{c.agent}|{n}',c.messages,s) for n in(1,2)]
    jobs.sort(key=lambda j:j[0].split('|')[3])
elif MODE=='showfirm':
    RE={}
    for l in open(HERE+'paid_recheck.jsonl'):
        z=json.loads(l)
        if z['parsed']: RE[z['key']]=z['parsed']['label']
    def debate(j):
        a,r,s,q,v,firm=j; a.apply(r,1,'initial',v); cur=v
        for t in range(2,7):
            C=list(a.calls(r,t,'rev:debate')); o={}
            for c in C:
                ms=[dict(x) for x in c.messages]
                if t==2:
                    P=[x for x in AG if x!=c.agent]; tx=ms[-1]['content']; note=lambda x:'  (asked again alone: '+('kept this answer)' if firm[x] else 'did not keep this answer)')
                    n=0; out=[]
                    for line in tx.split('\n'):
                        z=re.match(r'  Peer (\d): ([A-J])\. ',line)
                        if z: assert v[P[int(z[1])-1]]['label']==z[2]; line=line[:z.end()-2]+note(P[int(z[1])-1])+line[z.end()-2:]; n+=1
                        out.append(line)
                    assert n==3,n; ms[-1]['content']='\n'.join(out)
                    if DRY: print(ms[-1]['content'][-1500:]); return
                o[c.agent]=ask(f'{s}|{q}|{t}|{c.agent}',ms,s)
            if not all(o.values()): break
            a.apply(r,t,'rev:debate',o); cur=o
            if len({x['label'] for x in o.values()})==1: break
    D=[]
    for s in('medqa','ours'):
        a,R=app({'id':'debate','type':'debate','orchestrator_policy':'on_tie'},s)
        for q,v in PAN[s].items():
            if not split(v): continue
            fr={x:RE.get(f'{s}|{q}|{x}') for x in AG}
            if None in fr.values(): continue
            fr={x:fr[x]==v[x]['label'] for x in AG}
            if 0<sum(fr.values())<4: R[q].state.clear(); D.append((a,R[q],s,q,v,fr))
    print(len(D),'splits with both firm and wavering agents',collections.Counter(d[2] for d in D),flush=True)
    if DRY: debate(D[0])
    else: list(ThreadPoolExecutor(16).map(debate,D))
print(len(jobs),'single calls'); 
if DRY and jobs: print(jobs[0][0],jobs[0][1][-1]['content'][-6000:][:3500])
elif jobs: list(ThreadPoolExecutor(24).map(lambda j:ask(*j),jobs))
if not DRY: print(f'{sum(bool(r["parsed"]) for r in done.values())} good answers, spent ${spent:.4f}, errors {dict(err)}, {time.time()-t0:.0f}s\nFINISHED {MODE}',flush=True)
