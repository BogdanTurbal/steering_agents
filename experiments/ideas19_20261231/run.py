"""Ten Gemini Helium agents, same brief, different lens. Each runs in an empty folder in plan mode and sees only brief.md."""
import subprocess,time,re,os,concurrent.futures as cf
H=os.path.dirname(os.path.abspath(__file__)); B=open(H+'/brief.md').read(); L={
'physicist':'statistical physics: symmetries, conserved quantities, phase transitions, relaxation times, fluctuation-response relations',
'bayesian':'Bayesian statistics and information theory: what is identifiable, how much information about the truth each observation can carry, sufficient statistics',
'psychologist':'human group psychology: hidden profiles, pluralistic ignorance, minority influence, anchoring, metacognition',
'economist':'economics and mechanism design: herding, information cascades, scoring rules, prediction markets, the surprisingly popular answer',
'psychometrician':'test theory: item difficulty and discrimination, distractor design, bad answer keys, question types that behave differently',
'evolution':'evolutionary biology and ecology: drift against selection, fitness landscapes, mutation (new answers), population size',
'epidemiologist':'causal inference: confounding, selection on splits, natural experiments, mediation, instruments',
'interpretability':'how language models work inside: sampling noise, token probabilities, prompt sensitivity, sycophancy, copied text, position effects',
'linguist':'linguistics and argumentation: hedging, contradiction, specificity, what the reasoning text says about rejected options',
'sceptic':'hostile reviewer: which of our stated findings is most likely an artefact, and which single check would expose it'}
t0=time.time(); print(f'{len(L)} Gemini Helium agents looking for new questions\n',flush=True)
def go(n):
    d=f'{H}/empty/{n}'; os.makedirs(d,exist_ok=True)
    for a in range(2):
        r=subprocess.run(['agy','-p',B.replace('@@LENS@@',L[n]),'--model','gemini-helium-high','--mode','plan','--sandbox','--print-timeout','8m'],cwd=d,stdin=subprocess.DEVNULL,capture_output=True,text=True)
        if len(re.findall(r'^###? ',r.stdout,re.M))>=3: break
    open(f'{H}/out/{n}.md','w').write(r.stdout); open(f'{H}/out/{n}.err','w').write(r.stderr); return n,r
with cf.ThreadPoolExecutor(10) as ex:
    for i,f in enumerate(cf.as_completed([ex.submit(go,n) for n in L]),1):
        n,r=f.result(); T=re.findall(r'^###? (.+)',r.stdout,re.M); print(f'[{i}/{len(L)}] {time.time()-t0:4.0f}s  {n}'+('' if T else f'  NO IDEAS (exit {r.returncode}) {r.stderr[-200:]}')); [print('        -',t) for t in T]; print(flush=True)
open(H+'/done','w').write('ok'); print('All finished.')
