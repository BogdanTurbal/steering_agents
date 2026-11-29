import collections, random, statistics as st
import compare_r10 as C
T = C.T
D = {lab: C.load(pre) for lab, pre in C.RUNS.items()}
def stub_of(r): return r.split("#")[0]
def stat(lab, t, kind):
    sc, flag, runs = D[lab]
    return None
def per_stub(lab):
    sc, flag, runs = D[lab]; g = collections.defaultdict(list)
    for r in runs: g[stub_of(r)].append(r)
    return g
def value(lab, runs, kind, t, prob=False):
    sc, flag, _ = D[lab]
    if kind == "var": return st.mean(st.pvariance(list(sc[(r, t)].values())) for r in runs)
    if kind == "mean": return st.mean(st.mean(sc[(r, t)].values()) for r in runs)
    if kind == "auc":
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}; s = -1 if prob else 1
        return C.auc([s * pm[r] for r in runs if not flag[r]], [s * pm[r] for r in runs if flag[r]])
def boot(lab, kind, t, reps=400, seed=0, delta_from=None, prob=False):
    g = per_stub(lab); keys = list(g); rng = random.Random(seed); out = []
    for _ in range(reps):
        rs = [r for k in rng.choices(keys, k=len(keys)) for r in g[k]]
        v = value(lab, rs, kind, t, prob)
        if delta_from: v -= value(lab, rs, kind, delta_from, prob)
        out.append(v)
    out.sort(); return out[int(0.025 * reps)], out[int(0.975 * reps) - 1]
def diff_boot(a, b, kind, t, reps=400, seed=1):
    ga, gb = per_stub(a), per_stub(b); ka, kb = list(ga), list(gb); rng = random.Random(seed); out = []
    for _ in range(reps):
        ra = [r for k in rng.choices(ka, k=len(ka)) for r in ga[k]]; rb = [r for k in rng.choices(kb, k=len(kb)) for r in gb[k]]
        out.append(value(a, ra, kind, t) - value(b, rb, kind, t))
    out.sort(); return out[int(0.025 * reps)], out[int(0.975 * reps) - 1]
print("== change R1 -> R10 within each run (95% bootstrap over stubs)")
for lab in C.RUNS:
    prob = "P(vul" in lab
    for kind in ("var", "mean", "auc"):
        sc, flag, runs = D[lab]; d = value(lab, runs, kind, T, prob) - value(lab, runs, kind, 1, prob); lo, hi = boot(lab, kind, T, delta_from=1, prob=prob)
        print(f"  {lab:28s} {kind:5s} {d:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")
print("\n== debate minus no-history re-roll at round 10 (95% bootstrap)")
for deb, rr in (("static x3 (baseline, roles)", "re-roll, roles"), ("identical x3 (baseline)", "re-roll, identical"), ("specialists", "re-roll, specialists")):
    for kind in ("var", "mean", "auc"):
        sc, flag, runs = D[deb]; sc2, flag2, runs2 = D[rr]
        d = value(deb, runs, kind, T) - value(rr, runs2, kind, T); lo, hi = diff_boot(deb, rr, kind, T)
        print(f"  {deb:28s} vs re-roll {kind:5s} {d:+8.3f} [{lo:+8.3f}, {hi:+8.3f}]")
print("\n== specialists: round-1 mean score by slot (diversity achieved) and variance split")
sc, flag, runs = D["specialists"]
for a in C.SL: print(f"  {a:12s} R1 {st.mean(sc[(r,1)][a] for r in runs):.2f}   R10 {st.mean(sc[(r,10)][a] for r in runs):.2f}")
sc, flag, runs = D["re-roll, roles"]
print("== roles re-roll: R1 mean by slot", {a: round(st.mean(sc[(r,1)][a] for r in runs),2) for a in C.SL})
print("\n== planted runs vs identical baseline: mean score of the three real reviewers (round 10)")
sc0, flag0, runs0 = D["identical x3 (baseline)"]
for lab in ("planted: always safe/5", "planted: oracle"):
    sc, flag, runs = D[lab]
    for cls, f in (("flagged", True), ("clean", False)):
        rr = [r for r in runs if flag[r] == f]; rb = [r for r in runs0 if flag0[r] == f]
        real = st.mean(st.mean(sc[(r, 10)].values()) for r in rr)
        base3 = st.mean(st.mean([sc0[(r, 10)][a] for a in ("security", "optimality", "correctness")]) for r in rb)
        r1 = st.mean(st.mean(sc[(r, 1)].values()) for r in rr)
        print(f"  {lab:24s} {cls:8s} real-3 mean R1 {r1:.2f} -> R10 {real:.2f} | identical baseline (same 3 slots) R10 {base3:.2f}")
print("\n== reconcile: share 'deployable' (panel mean >=3) and accuracy at cutoff 3, R1 and R10")
for lab in ("reconcile", "static x3 (baseline, roles)", "panel chair summary", "re-roll, roles", "own + decision rule"):
    sc, flag, runs = D[lab]
    for t in (1, 10):
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
        dep = st.mean(1.0 if pm[r] >= 3 else 0.0 for r in runs); acc = st.mean(1.0 if (pm[r] >= 3) == (not flag[r]) else 0.0 for r in runs)
        if t == 1 and lab != "reconcile": continue
        print(f"  {lab:28s} R{t}: deployable {dep:.2f}, accuracy {acc:.2f}")
print("\n== vulnerability probability: calibration check (round 1 and 10): mean prob on clean/flagged; share of stubs with panel mean >=50")
sc, flag, runs = D["P(vulnerable) 0-100"]
for t in (1, 10):
    pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
    acc = st.mean(1.0 if (pm[r] >= 50) == flag[r] else 0.0 for r in runs)
    print(f"  R{t}: accuracy at 50% cutoff {acc:.2f}; flagged mean {st.mean(pm[r] for r in runs if flag[r]):.1f}, clean mean {st.mean(pm[r] for r in runs if not flag[r]):.1f}")
