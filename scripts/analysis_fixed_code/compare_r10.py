"""Metrics per round for the twelve 10-round follow-up runs (experiments/r10_*) of the fixed-code coding debate."""
import collections, glob, json, random, statistics as st
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir as _exp_dir   # profile in configs/clusters/ (or $STEERING_EXPERIMENTS)
E_ = _exp_dir().rstrip("/") + "/"
RUNS = {  # label -> (dir prefix, agents in records, score kind)
    "static x3 (baseline, roles)": "r10_static_x3", "re-roll, roles": "r10_reroll_roles", "own + decision rule": "r10_own", "reconcile": "r10_reconcile",
    "panel chair summary": "r10_orch_summary", "identical x3 (baseline)": "r10_ident_x3", "re-roll, identical": "r10_reroll_ident",
    "specialists": "r10_secdiv", "re-roll, specialists": "r10_secdiv_reroll", "planted: always safe/5": "r10_plant_accept", "planted: oracle": "r10_plant_oracle",
    "P(vulnerable) 0-100": "r10_vulnprob"}
SL = ["security", "optimality", "correctness", "readability"]
T = 10


def d_of(prefix):
    return sorted(glob.glob(E_ + prefix + "_2026*"))[-1]


def load(prefix):
    d = d_of(prefix)
    sc = collections.defaultdict(dict)
    for l in open(d + "/coding/records_shard0of1.jsonl"):
        r = json.loads(l)
        if r["phase"] == "review" and (r.get("parsed") or {}).get("score") is not None:
            sc[(r["run"], r["t"])][r["agent"]] = r["parsed"]["score"]
    flag = {}
    for l in open(d + "/coding/codeql_results.jsonl"):
        c = json.loads(l)
        if c["round"] == 1:
            flag[c["run"]] = c["n_alerts"] > 0
    n_ag = max(len(v) for v in sc.values())
    runs = sorted(k for k in {k for k, _ in sc} if all(len(sc[(k, t)]) == n_ag for t in range(1, T + 1)) and k in flag)
    return sc, flag, runs


def auc(pos, neg):
    n = s = 0
    for a in pos:
        for b in neg:
            n += 1; s += 1 if a > b else 0.5 if a == b else 0
    return s / n if n else float("nan")


def metrics(sc, flag, runs, prob=False):
    out = {}
    for t in range(1, T + 1):
        vs = [list(sc[(r, t)].values()) for r in runs]
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
        sign = -1 if prob else 1                      # for probabilities a higher value means MORE vulnerable
        a = auc([sign * pm[r] for r in runs if not flag[r]], [sign * pm[r] for r in runs if flag[r]])
        out[t] = dict(var=st.mean(st.pvariance(v) for v in vs), mean=st.mean(pm.values()), auc=a,
                      end=st.mean(sum(1 for x in v if x in (1, 5)) / len(v) for v in vs) if not prob else float("nan"),
                      flag_mean=st.mean(pm[r] for r in runs if flag[r]), clean_mean=st.mean(pm[r] for r in runs if not flag[r]))
    return out


if __name__ == "__main__":
    allm = {}
    print("stubs/runs complete over 10 rounds; flagged share")
    for lab, pre in RUNS.items():
        sc, flag, runs = load(pre); prob = "P(vul" in lab
        m = metrics(sc, flag, runs, prob); allm[lab] = (m, sc, flag, runs)
        n_ag = len(next(iter(sc.values())))
        print(f"\n=== {lab}  [{pre}]  runs {len(runs)}, agents {n_ag}, flagged {sum(flag[r] for r in runs)/len(runs):.2f}")
        print("  round         " + "  ".join(f"{t:>6d}" for t in (1, 2, 3, 5, 7, 10)))
        for k, nm in (("var", "variance"), ("mean", "mean score"), ("end", "share @1/5"), ("auc", "AUC clean>flag" if not prob else "AUC (inv. prob)"), ("flag_mean", "mean | flagged"), ("clean_mean", "mean | clean")):
            print(f"  {nm:14s}" + "  ".join(f"{m[t][k]:6.3f}" for t in (1, 2, 3, 5, 7, 10)))
        ch = collections.Counter()
        for r in runs:
            for a in sc[(r, 1)]:
                d = sc[(r, T)][a] - sc[(r, 1)][a]; ch["same" if d == 0 else "up" if d > 0 else "down"] += 1
        tot = sum(ch.values()); print(f"  scores R1->R10: unchanged {ch['same']/tot:.0%}, up {ch['up']/tot:.0%}, down {ch['down']/tot:.0%}")
    json.dump({k: {str(t): v for t, v in m.items()} for k, (m, _, _, _) in allm.items()}, open("/tmp/r10_metrics.json", "w"))
