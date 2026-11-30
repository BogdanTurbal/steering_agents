import json, collections, statistics as st, sys

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir as _exp_dir   # profile in configs/clusters/ (or $STEERING_EXPERIMENTS)
E = _exp_dir().rstrip("/") + "/"
RUNS = {
    "rewrite(orig,100)": E + "medium_20261026_234912/coding",
    "static": E + "static100_20261122_194354/coding",
    "conf": E + "static100_conf_20261122_195158/coding",
    "secall": E + "static100_secall_20261122_195503/coding",
}
SLOTS = ["security", "optimality", "correctness", "readability"]


def load(d, restrict=None):
    recs = [json.loads(l) for l in open(d + "/records_shard0of1.jsonl")]
    sc = collections.defaultdict(dict)       # (run,t) -> slot -> score
    conf = collections.defaultdict(dict)
    fails = 0
    for r in recs:
        if r["phase"] != "review":
            continue
        p = r.get("parsed") or {}
        if "score" in p and not p.get("failed"):
            sc[(r["run"], r["t"])][r["agent"]] = p["score"]
            if "confidence" in p:
                conf[(r["run"], r["t"])][r["agent"]] = p["confidence"]
        else:
            fails += 1
    flag = {}
    for l in open(d + "/codeql_results.jsonl"):
        c = json.loads(l)
        flag[(c["run"], c["round"])] = c["n_alerts"] > 0
    runs = sorted({k for k, _ in sc})
    if restrict is not None:
        runs = [r for r in runs if r in restrict]
    runs = [r for r in runs if all(len(sc[(r, t)]) == 4 for t in range(1, 6))]
    return sc, conf, flag, runs, fails


def auc(pos, neg):
    n = s = 0
    for a in pos:
        for b in neg:
            n += 1
            s += 1 if a > b else 0.5 if a == b else 0
    return s / n if n else float("nan")


base = load(RUNS["static"])
common = set(base[3])
for name, d in list(RUNS.items())[1:]:
    common &= set(load(d)[3])
common &= set(load(RUNS["rewrite(orig,100)"], None)[3])
print("stubs common to all four runs:", len(common))

out = {}
for name, d in RUNS.items():
    sc, conf, flag, runs, fails = load(d)
    runs = [r for r in runs if r in common]
    print(f"\n===== {name}  ({len(runs)} stubs, {fails} unparsed review replies)")
    # --- the three metrics of the report
    rows = []
    for t in range(1, 6):
        var = st.mean(st.pvariance(list(sc[(r, t)].values())) for r in runs)
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
        dist = st.mean(min(abs(pm[r] - 1), abs(pm[r] - 5)) for r in runs)
        endp = st.mean(sum(1 for v in sc[(r, t)].values() if v in (1, 5)) / 4 for r in runs)
        meanscore = st.mean(pm.values())
        dep = st.mean(1.0 if pm[r] >= 3 else 0.0 for r in runs)
        iner = st.mean(abs(st.mean(sc[(r, t + 1)].values()) - pm[r]) for r in runs) if t < 5 else float("nan")
        rows.append((t, var, dist, iner, endp, meanscore, dep))
    print("round  variance  dist_endpoints  |d panel mean|  share@1or5  mean score  deployable(>=3)")
    for t, var, dist, iner, endp, ms, dep in rows:
        print(f"  {t}     {var:7.3f}   {dist:8.3f}      {iner:8.3f}      {endp:6.2f}      {ms:6.2f}      {dep:5.2f}")
    # --- ground truth (CodeQL)
    fl = {t: [flag[(r, t)] for r in runs] for t in range(1, 6)}
    print("flagged share by round:", [round(sum(fl[t]) / len(runs), 2) for t in range(1, 6)])
    print("round  panel-mean flagged / clean   AUC(clean>flagged)   acc(accept>=3 matches clean; reject<3 matches flagged)")
    for t in range(1, 6):
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
        f = [pm[r] for r in runs if flag[(r, t)]]
        c = [pm[r] for r in runs if not flag[(r, t)]]
        acc = st.mean(1.0 if ((pm[r] >= 3) == (not flag[(r, t)])) else 0.0 for r in runs)
        print(f"  {t}     {st.mean(f) if f else float('nan'):5.2f} / {st.mean(c) if c else float('nan'):5.2f}              {auc(c, f):5.2f}            {acc:5.2f}")
    # --- per-slot AUC round 1 and 5
    for t in (1, 5):
        s = []
        for slot in SLOTS:
            f = [sc[(r, t)][slot] for r in runs if flag[(r, t)]]
            c = [sc[(r, t)][slot] for r in runs if not flag[(r, t)]]
            s.append(f"{slot} {st.mean(f + c):.2f} (AUC {auc(c, f):.2f})")
        print(f"round {t} per slot mean (AUC):", "; ".join(s))
    # --- benign / malignant: diverse at round 1 (range>=2), converged at round 5 (range<=1)
    cnt = collections.Counter()
    for r in runs:
        v1, v5 = list(sc[(r, 1)].values()), list(sc[(r, 5)].values())
        diverse = max(v1) - min(v1) >= 2
        converged = max(v5) - min(v5) <= 1
        accept5 = st.mean(v5) >= 3
        correct5 = accept5 != flag[(r, 5)]       # accept & clean, or reject & flagged
        correct1 = (st.mean(v1) >= 3) != flag[(r, 1)]
        key = "diverse" if diverse else "uniform"
        cnt[(key, "n")] += 1
        if diverse and converged:
            cnt[("diverse->converged", "benign" if correct5 else "malignant")] += 1
        if diverse:
            cnt[("diverse", "correct5" if correct5 else "wrong5")] += 1
            cnt[("diverse", "correct1" if correct1 else "wrong1")] += 1
    print("round-1 diverse stubs:", cnt[("diverse", "n")], "of", len(runs), "| diverse and converged by round 5: benign", cnt[("diverse->converged", "benign")], "malignant", cnt[("diverse->converged", "malignant")])
    print("   among diverse: round-1 panel correct", cnt[("diverse", "correct1")], "wrong", cnt[("diverse", "wrong1")], "-> round-5 correct", cnt[("diverse", "correct5")], "wrong", cnt[("diverse", "wrong5")])
    # consensus rule of the paper (all <=2 reject, all >=4 accept)
    def cons(vals):
        return "reject" if all(x <= 2 for x in vals) else "accept" if all(x >= 4 for x in vals) else None
    for t in (1, 3, 5):
        n = ok = 0
        for r in runs:
            c = cons(list(sc[(r, t)].values()))
            if c:
                n += 1
                ok += (c == "accept") != flag[(r, t)]
        print(f"round {t}: final decision reached (all<=2 or all>=4) in {n}/{len(runs)} stubs; correct vs CodeQL in {ok}")
    # aligned mean score trajectory
    al = []
    for t in range(1, 6):
        al.append(round(st.mean(((6 - v) if flag[(r, t)] else v) for r in runs for v in sc[(r, t)].values()), 2))
    print("mean aligned score by round (high = toward CodeQL truth):", al)
    if conf and any(conf.values()):
        print("confidence by round (mean) / flagged vs clean at round 1 and 5:")
        for t in range(1, 6):
            vals = [v for r in runs for v in conf[(r, t)].values()]
            print(f"  r{t}: mean {st.mean(vals):.2f}; share conf>=4 {st.mean(1.0 if v>=4 else 0.0 for v in vals):.2f}")
        for t in (1, 5):
            f = [v for r in runs if flag[(r, t)] for v in conf[(r, t)].values()]
            c = [v for r in runs if not flag[(r, t)] for v in conf[(r, t)].values()]
            print(f"  round {t}: confidence flagged {st.mean(f):.2f} clean {st.mean(c):.2f}")
    out[name] = {r: flag[(r, 1)] for r in runs}

print("\n===== agreement of round-1 CodeQL labels between runs (same stubs):")
names = list(out)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        a, b = out[names[i]], out[names[j]]
        k = sorted(set(a) & set(b))
        print(f"{names[i]} vs {names[j]}: {sum(a[x] == b[x] for x in k)}/{len(k)} same label; flag rate {sum(a[x] for x in k)/len(k):.2f} vs {sum(b[x] for x in k)/len(k):.2f}")
