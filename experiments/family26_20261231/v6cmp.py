"""The choice model from Bohdan's PDF on the same answers as onevar.py. score = theta*log(own knowledge) + kappa*own + lambda[peers] + tau*right"""
import sys,json,copy,contextlib,io,os; sys.path.insert(0,'../pull23_20261231'); import pm; from pm import *
A=json.load(open('../laws18_20261231/all.json')); G=A['gold']; W=[w for w in A['firm'] if w['h1'] and None not in w['h1']+w['l0']+w['s'] and len(set(w['l0']))>1]
F={w['q']:collections.Counter(a for a,b in zip(w['l0'],w['s']) if a==b) for w in W}; RE={w['q']:w['s'] for w in W}
h=os.getcwd(); os.chdir('../split155_20261230'); ns={'__name__':'x'}
with contextlib.redirect_stdout(io.StringIO()): exec(open('analyze.py').read().split('# choice model')[0],ns)
os.chdir(h); FR={q:list(v) for q,v in ns['Fr'].items() if len(v)==4}; L0=ns['L0']
pm.P0.update(l1=1.,l2=2.,l3=3.); base_ll=pm.loglik
def ll6(d,p):
    if 'v6' not in p: return base_ll(d,p)
    e=copy.copy(d); m=d.pe; e.pe=p['l1']*(m==1)+p['l2']*(m==2)+p['l3']*(m==3); return base_ll(e,{**p,'c1':1.})
pm.loglik=ll6; ZERO=dict(k1=0.,c1=0.,tau=0.)
def go(title,WW,K):
    d=Data([dict(q=w['q'],H=[w['l0'],w['h1']]) for w in WW],G); d.draws(1024,2); n=d.na.sum(); print(f'\n=== {title}: {d.nq} questions, {int(n)} answers',flush=True); lp=lambda q,x:float(np.log(K[q].count(x)+.25)); fm=lambda q,x:F[q][x]; E={}
    def out(name,e): E[name]=e; r=E.get('current'); print('%-52s %.3f%s'%(name,e.sum()/n,'' if r is None or name=='current' else ' | current better by '+cmp(d,e,r)),flush=True)
    def run(name,free,cov=None,v6=False):
        d.X=None
        if cov: d.cov(cov)
        old=dict(pm.P0); pm.P0.update({k:0. for k in ZERO if k not in free}); 
        if v6: pm.P0['v6']=1
        try: p,_,e=cv(d,free)
        finally: pm.P0.clear(); pm.P0.update(old)
        out(name,e); print('     ',{k:round(v,2) for k,v in p.items()})
    run('current',['k1','c1','sQ','tau'])
    d.cov([lp]); z={**P0,**{k:torch.tensor(float(v),device=dev) for k,v in dict(x0=.54,k1=1.15,l1=1.59,l2=2.60,l3=3.37,tau=.60).items()},'v6':1}; out('PDF, its own numbers',-pm.loglik(d,z).cpu().numpy()); z={**z,'tau':torch.tensor(0.,device=dev)}; out('PDF, its own numbers, no right answer',-pm.loglik(d,z).cpu().numpy())
    V=['x0','k1','l1','l2','l3']; run('PDF refitted',V+['tau'],[lp],True); run('PDF refitted, no right answer',V,[lp],True); run('PDF refitted + pull',V+['tau','sQ'],[lp],True)
    d.cov([fm]); out('1.39 x firm',-pm.loglik(d,ten({**ZERO,'x0':1.39})).cpu().numpy()); run('votes only',['k1','c1']); run('current + firm',['k1','c1','sQ','tau','x0'],[fm]); run('votes + pull, no right answer',['k1','c1','sQ'])
    print('1.39 better than PDF refitted by',cmp(d,E['PDF refitted'],E['1.39 x firm']),'| than PDF own numbers by',cmp(d,E['PDF, its own numbers'],E['1.39 x firm']),'| current+firm better than PDF+pull by',cmp(d,E['PDF refitted + pull'],E['current + firm']))
S=[w for w in W if w['q'] in FR]; print('first answers match the saved ones:',np.mean([list(L0[w['q']])==w['l0'] for w in S]))
go('own knowledge from 4 fresh answers',S,FR); go('own knowledge from the 4 private re-checks',W,RE)
