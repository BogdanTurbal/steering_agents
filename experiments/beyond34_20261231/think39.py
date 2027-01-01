"""Note 39: Qwen4 itself as referee and alone, low and high effort, 40 of the 684 questions of note 38.
DeepSeek as referee. Arms: solo (all options), ref (only the answers somebody proposed, shuffled, no votes; questions where the 8 agents do not all agree).
usage: referee.py [--pilot] [--variant=:batch]. Hard stop $0.15 over paid_referee*.jsonl. Resumable."""
import json,sys,os,time,threading,glob,re,collections,contextlib,io,random
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze34.py').read())
import httpx; from concurrent.futures import ThreadPoolExecutor
PILOT='--pilot' in sys.argv; V=next((a[10:] for a in sys.argv if a.startswith('--variant=')),''); M='qwen/qwen4-35b-a3b'; CAP=.15; MT=16000; OUT='paid_think39.jsonl'
Q={w['q']:w['l'] for w in json.load(open('../laws18_20261231/all.json'))['first']}; E=panels('ours'); D={str(j['id']):j['input'] for j in map(json.loads,open('../../data/demian/healthcare/data.jsonl'))}; AJ=json.load(open('../laws18_20261231/all.json')); old={q for q in E if q in Q}; P={w['q']:w['H'][0] for w in AJ['deb'] if w['plain'] and w['model']=='Qwen4' and None not in w['H'][0] and len(set(w['H'][0]))>1 and w['q'] not in old}; qs=sorted(P)
def prompt(q,arm):
    o=D[q]['options']; stem=D[q]['question'].split('\nAnswer Choices:')[0]; c=sorted(set(P[q]))
    if arm.startswith('solo'): c=sorted(o); intro='Answer this medical multiple-choice question.'
    else: random.Random('r'+q).shuffle(c); intro='Several doctors answered this medical question. Below are the different answers they proposed, in random order. Decide which one is correct.'
    return intro+'\n\nQuestion: '+stem+'\n\n'+'\n'.join(f'{x}. {o[x]}' for x in c)+'\n\nEnd with one line: FINAL: <letter>',c
qs=random.Random(39).sample(qs,40); jobs=[(q,a+'-'+e) for q in qs for e in('high','low') for a in('ref','solo')]
if PILOT: jobs=[j for j in jobs if j[1]=='solo'][:3]+[j for j in jobs if j[1]=='ref'][:3]
done={}; spent=0
for f in glob.glob('paid_think39.jsonl'):
    for l in open(f):
        z=json.loads(l); spent+=z['cost']
        if z['label'] and not PILOT: done[z['key']]=z
fly=0; lock=threading.Lock(); err=collections.Counter(); t0=time.time(); out=open(OUT,'a',buffering=1); RES=.0015
H={'Authorization':'Bearer '+open(os.path.expanduser('~/.config/openrouter.key')).read().strip()}; cl=httpx.Client(timeout=300,headers=H,limits=httpx.Limits(max_connections=100))
def go(j):
    global spent,fly
    q,arm=j; k=f'{arm}|{q}'
    if k in done: return
    p,c=prompt(q,arm)
    for a in range(3):
        while True:
            with lock:
                if spent+(fly+1)*.003<=CAP: fly+=1; break
                if fly==0: err['cap']+=1; return
            time.sleep(.3)
        co=0; lab=None; u={}; x=''; fr=None; t=time.time()
        try:
            w=cl.post('https://openrouter.ai/api/v1/chat/completions',json=dict(model=M,messages=[dict(role='user',content=p)],max_tokens=MT,temperature=1.0,top_p=.95,top_k=20,reasoning={'effort':arm.split('-')[1]},usage={'include':True},provider={'order':['wafer/fp8'],'allow_fallbacks':False})).json(); u=w.get('usage') or {}; co=float(u.get('cost') or 0)
            if 'choices' in w:
                x=w['choices'][0]['message'].get('content') or ''; fr=w['choices'][0].get('finish_reason'); m=re.findall(r'FINAL:\W*([A-J])\b',x); lab=m[-1] if m and m[-1] in c else None
            else: err[str(w.get('error'))[:200]]+=1; time.sleep(2+3*a)
        except Exception as e: err[type(e).__name__]+=1; time.sleep(2)
        with lock:
            fly-=1; spent+=co; z=dict(key=k,label=lab,text=x,cost=co,finish=fr,tok=[u.get('prompt_tokens'),u.get('completion_tokens'),(u.get('completion_tokens_details') or {}).get('reasoning_tokens')],s=round(time.time()-t),model=M)
            if co or lab: out.write(json.dumps(z)+'\n')
            if lab: done[k]=z
            if PILOT: print(k,lab,z['tok'],fr,f'${co:.5f}',z['s'],'s',flush=True)
            elif len(done)%20==0: print(f'{len(done)}/{len(jobs)} answers, {time.time()-t0:.0f}s, ${spent:.4f} of ${CAP}',flush=True)
        if lab: return
        if PILOT or fr=='length': return
if __name__=='__main__':
    print(len(qs),'questions',collections.Counter(a for _,a in jobs),M,flush=True); list(ThreadPoolExecutor(40).map(go,jobs)); print(f'{len(done)} good answers of {len(jobs)}, total spent ${spent:.4f}, errors {dict(err)}, {time.time()-t0:.0f}s\nFINISHED referee',flush=True)
