import json,collections,statistics as st
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir as _exp_dir   # profile in configs/clusters/ (or $STEERING_EXPERIMENTS)
E_ = _exp_dir().rstrip("/") + "/"
RUNS={"static old":"static100_20261122_194354","static neutral":"neutral100_static_20261122_205628","conf neutral":"neutral100_conf_20261122_205640","identical old":"static100_secall_20261122_195503","identical neutral":"neutral100_secall_20261122_205640"}
SL=["security","optimality","correctness","readability"]
def auc(pos,neg):
    n=s=0
    for a in pos:
        for b in neg:
            n+=1; s+=1 if a>b else .5 if a==b else 0
    return s/n
def best_acc(score,flag,runs):
    # best threshold accuracy (optimistic, tuned on the same data) for score = higher means clean
    vals=sorted({score[r] for r in runs}); best=0
    for th in vals:
        best=max(best,st.mean(1.0 if (score[r]>=th)==(not flag[r]) else 0.0 for r in runs))
    return best
print("AUC (clean>flagged) of different ways to read the panel; flag rate 50%")
for n,d in RUNS.items():
    sc=collections.defaultdict(dict); flag={}
    for l in open(E_+d+"/coding/records_shard0of1.jsonl"):
        r=json.loads(l)
        if r["phase"]=="review" and (r.get("parsed") or {}).get("score") is not None: sc[(r["run"],r["t"])][r["agent"]]=r["parsed"]["score"]
    for l in open(E_+d+"/coding/codeql_results.jsonl"):
        c=json.loads(l); flag[c["run"]]=c["n_alerts"]>0
    runs=sorted(k for k in {k for k,_ in sc} if all(len(sc[(k,t)])==4 for t in range(1,6)))
    def A(f): 
        s={r:f(r) for r in runs}
        return auc([s[r] for r in runs if not flag[r]],[s[r] for r in runs if flag[r]]),best_acc(s,flag,runs)
    agg={
     "panel mean, round 1 (independent)":lambda r: st.mean(sc[(r,1)].values()),
     "panel mean, round 5 (after debate)":lambda r: st.mean(sc[(r,5)].values()),
     "mean over all 5 rounds":lambda r: st.mean(v for t in range(1,6) for v in sc[(r,t)].values()),
     "min over reviewers, round 1":lambda r: min(sc[(r,1)].values()),
     "min over reviewers, round 5":lambda r: min(sc[(r,5)].values()),
     "security reviewer only, round 1":lambda r: sc[(r,1)]["security"],
     "security reviewer only, round 5":lambda r: sc[(r,5)]["security"],
     "security+correctness mean, round 5":lambda r: st.mean([sc[(r,5)]["security"],sc[(r,5)]["correctness"]]),
    }
    print(f"\n== {n}")
    for k,f in agg.items():
        a,b=A(f); print(f"  {k:38s} AUC {a:.2f}   best-cutoff accuracy {b:.2f}")
    # selective prediction: does round-1 disagreement flag the stubs where the panel is wrong?
    spread={r:max(sc[(r,1)].values())-min(sc[(r,1)].values()) for r in runs}
    pm1={r:st.mean(sc[(r,1)].values()) for r in runs}
    rank=sorted(runs,key=lambda r:spread[r])
    for name,grp in (("least-disagreement third",rank[:33]),("most-disagreement third",rank[-33:])):
        acc=st.mean(1.0 if (pm1[r]>=3)==(not flag[r]) else 0.0 for r in grp)
        print(f"  round-1 panel accuracy, {name}: {acc:.2f}")
