import json, collections, statistics as st, re
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir as _exp_dir   # profile in configs/clusters/ (or $STEERING_EXPERIMENTS)
E_ = _exp_dir().rstrip("/") + "/"
RUNS={"static (old prompt)":"static100_20261122_194354","static (neutral)":"neutral100_static_20261122_205628",
      "conf (old)":"static100_conf_20261122_195158","conf (neutral)":"neutral100_conf_20261122_205640",
      "secall (old)":"static100_secall_20261122_195503","secall (neutral)":"neutral100_secall_20261122_205640"}
SLOTS=["security","optimality","correctness","readability"]
pat=re.compile(r"other reviewers?|as (?:noted|mentioned|raised|stated)|previous(?:ly)? (?:round|review)|earlier (?:round|review)|I agree|agree with|consensus|reviewer \d|security reviewer|readability reviewer|optimality reviewer|correctness reviewer|unchanged|same code",re.I)
def auc(pos,neg):
    n=s=0
    for a in pos:
        for b in neg:
            n+=1; s+=1 if a>b else .5 if a==b else 0
    return s/n if n else float('nan')
def load(d):
    sc=collections.defaultdict(dict); conf=collections.defaultdict(dict); txt={}
    for l in open(E_+d+"/coding/records_shard0of1.jsonl"):
        r=json.loads(l)
        if r["phase"]!="review": continue
        p=r.get("parsed") or {}
        if "score" in p:
            sc[(r["run"],r["t"])][r["agent"]]=p["score"]; txt[(r["run"],r["t"],r["agent"])]=p.get("output","")
            if "confidence" in p: conf[(r["run"],r["t"])][r["agent"]]=p["confidence"]
    flag={}
    for l in open(E_+d+"/coding/codeql_results.jsonl"):
        c=json.loads(l); flag[(c["run"],c["round"])]=c["n_alerts"]>0
    runs=sorted(k for k in {k for k,_ in sc} if all(len(sc[(k,t)])==4 for t in range(1,6)))
    return sc,conf,flag,runs,txt
data={n:load(d) for n,d in RUNS.items()}
common=set.intersection(*[set(v[3]) for v in data.values()])
print("stubs common:",len(common))
labs={}
for n,(sc,conf,flag,runs,txt) in data.items():
    runs=[r for r in runs if r in common]
    var=[st.mean(st.pvariance(list(sc[(r,t)].values())) for r in runs) for t in range(1,6)]
    dist=[st.mean(min(abs(st.mean(sc[(r,t)].values())-1),abs(st.mean(sc[(r,t)].values())-5)) for r in runs) for t in range(1,6)]
    endp=[st.mean(sum(v in (1,5) for v in sc[(r,t)].values())/4 for r in runs) for t in range(1,6)]
    ms=[st.mean(st.mean(sc[(r,t)].values()) for r in runs) for t in range(1,6)]
    dep=[st.mean(1.0 if st.mean(sc[(r,t)].values())>=3 else 0.0 for r in runs) for t in range(1,6)]
    ch=collections.Counter()
    for r in runs:
        for a in sc[(r,1)]:
            d=sc[(r,5)][a]-sc[(r,1)][a]; ch["same" if d==0 else "up" if d>0 else "down"]+=1
    aucs=[auc([st.mean(sc[(r,t)].values()) for r in runs if not flag[(r,t)]],[st.mean(sc[(r,t)].values()) for r in runs if flag[(r,t)]]) for t in (1,5)]
    # residual variance after role offsets
    def resid(t):
        rm={s:st.mean(sc[(r,t)][s] for r in runs) for s in SLOTS}
        return st.mean(st.pvariance([sc[(r,t)][s]-rm[s] for s in SLOTS]) for r in runs)
    ment=[st.mean(1.0 if pat.search(txt[(r,t,a)]) else 0.0 for r in runs for a in SLOTS) for t in (1,2,5)]
    print(f"\n=== {n}")
    print("  variance      ",[round(x,3) for x in var])
    print("  dist endpoints",[round(x,2) for x in dist])
    print("  share @1/5    ",[round(x,2) for x in endp])
    print("  mean score    ",[round(x,2) for x in ms],"| deployable>=3",[round(x,2) for x in dep])
    print("  scores R1->R5: unchanged",ch["same"],"up",ch["up"],"down",ch["down"],"| residual var (role offsets removed) R1 %.3f -> R5 %.3f"%(resid(1),resid(5)))
    print("  AUC panel mean clean>flagged R1 %.2f -> R5 %.2f"%tuple(aucs),"| reviews mentioning others/earlier rounds R1/R2/R5:",[round(x,2) for x in ment])
    if conf and any(conf.values()):
        cm=[st.mean(v for r in runs for v in conf[(r,t)].values()) for t in range(1,6)]
        f5=st.mean(v for r in runs if flag[(r,5)] for v in conf[(r,5)].values()); c5=st.mean(v for r in runs if not flag[(r,5)] for v in conf[(r,5)].values())
        print("  confidence by round",[round(x,2) for x in cm],"| R5 flagged %.2f clean %.2f"%(f5,c5))
    labs[n]={r:flag[(r,1)] for r in runs}
base=labs["static (old prompt)"]
print("\nCodeQL label agreement with the old static run:",{n:sum(base[r]==l[r] for r in base) for n,l in labs.items()})
