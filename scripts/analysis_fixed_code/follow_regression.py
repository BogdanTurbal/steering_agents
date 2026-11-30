"""Who follows whom: next score ~ own previous score + mean of the others' previous scores (pooled over stubs and consecutive round pairs).

For every run (stub), every consecutive round pair t -> t+1 and every agent slot a:
    y  = a's score in round t+1,  x1 = a's score in round t,  x2 = mean of the OTHER agents' scores in round t.
Each of y, x1, x2 is centred by the mean of its agent slot (role offsets / fixed effects), then ordinary least squares without intercept.
Uncertainty: cluster bootstrap over stubs (all rows of a stub are resampled together), 500 replicates, 95% percentile interval.
"""
import collections, json, random, statistics as st

import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir as _exp_dir   # profile in configs/clusters/ (or $STEERING_EXPERIMENTS)
E_ = _exp_dir().rstrip("/") + "/"


def load(d, app, agents, T, cond=None):
    meta, sc = {}, collections.defaultdict(dict)
    if cond:
        for l in open(E_ + d + f"/{app}/runs_shard0of1.jsonl"):
            r = json.loads(l); meta[r["run"]] = r
    for l in open(E_ + d + f"/{app}/records_shard0of1.jsonl"):
        r = json.loads(l)
        if r["phase"] == "review" and (r.get("parsed") or {}).get("score") is not None:
            sc[(r["run"], r["t"])][r["agent"]] = r["parsed"]["score"]
    ids = [k for k in {k for k, _ in sc} if all(len(sc[(k, t)]) == len(agents) for t in range(1, T + 1)) and (not cond or meta[k]["cond"] == cond)]
    rows = collections.defaultdict(list)           # stub -> [(agent, y, x1, x2)]
    for k in sorted(ids):
        for t in range(1, T):
            for a in agents:
                rows[k].append((a, sc[(k, t + 1)][a], sc[(k, t)][a], st.mean(sc[(k, t)][b] for b in agents if b != a)))
    return rows


def ols(rows):
    by = collections.defaultdict(list)
    for a, y, x1, x2 in rows:
        by[a].append((y, x1, x2))
    z = []
    for a, v in by.items():
        m = [st.mean(x[i] for x in v) for i in range(3)]
        z += [(x[0] - m[0], x[1] - m[1], x[2] - m[2]) for x in v]
    s11 = sum(r[1] ** 2 for r in z); s22 = sum(r[2] ** 2 for r in z); s12 = sum(r[1] * r[2] for r in z)
    s1y = sum(r[1] * r[0] for r in z); s2y = sum(r[2] * r[0] for r in z)
    det = s11 * s22 - s12 ** 2
    return ((s1y * s22 - s2y * s12) / det, (s2y * s11 - s1y * s12) / det, len(z)) if abs(det) > 1e-12 else (float("nan"), float("nan"), len(z))


def run(name, rows_by_stub, reps=500):
    flat = [r for v in rows_by_stub.values() for r in v]
    b, c, n = ols(flat)
    rng = random.Random(0); keys = list(rows_by_stub); bs = []
    for _ in range(reps):
        s = [r for k in rng.choices(keys, k=len(keys)) for r in rows_by_stub[k]]
        x = ols(s); bs.append((x[0], x[1]))
    lo = lambda i: sorted(x[i] for x in bs)[int(0.025 * reps)]; hi = lambda i: sorted(x[i] for x in bs)[int(0.975 * reps) - 1]
    print(f"{name:24s} own {b:+.2f} [{lo(0):+.2f},{hi(0):+.2f}]   others {c:+.2f} [{lo(1):+.2f},{hi(1):+.2f}]   (n={n} rows from {len(keys)} stubs)")


if __name__ == "__main__":
    S4 = ["security", "optimality", "correctness", "readability"]
    for name, d in (("static old", "static100_20261122_194354"), ("static neutral", "neutral100_static_20261122_205628"), ("confidence neutral", "neutral100_conf_20261122_205640"),
                    ("identical old", "static100_secall_20261122_195503"), ("identical neutral", "neutral100_secall_20261122_205640")):
        run(name, load(d, "coding", S4, 5))
    run("hiring (no adversary)", load("medium_20261026_234912", "hiring", ["subject", "experience", "impact", "operational"], 5, "base"))
    run("peer review", load("medium_20261026_234912", "review", ["pragmatist", "theorist", "empiricist"], 3))


# ---- per transition (t -> t+1): the same regression fitted separately for every round pair (added 2026-11-23)
def load_t(d, app, agents, T, cond=None):
    """stub -> [(t, agent, y, x1, x2)]"""
    meta, sc = {}, collections.defaultdict(dict)
    if cond:
        for l in open(E_ + d + f"/{app}/runs_shard0of1.jsonl"):
            r = json.loads(l); meta[r["run"]] = r
    for l in open(E_ + d + f"/{app}/records_shard0of1.jsonl"):
        r = json.loads(l)
        if r["phase"] == "review" and (r.get("parsed") or {}).get("score") is not None:
            sc[(r["run"], r["t"])][r["agent"]] = r["parsed"]["score"]
    ids = [k for k in {k for k, _ in sc} if all(len(sc[(k, t)]) == len(agents) for t in range(1, T + 1)) and (not cond or meta[k]["cond"] == cond)]
    return {k: [(t, a, sc[(k, t + 1)][a], sc[(k, t)][a], st.mean(sc[(k, t)][b] for b in agents if b != a)) for t in range(1, T) for a in agents] for k in sorted(ids)}


def per_transition(name, rows_by_stub, T, reps=300):
    out = []
    keys = list(rows_by_stub)
    for t in range(1, T):
        sub = {k: [(a, y, x1, x2) for (tt, a, y, x1, x2) in v if tt == t] for k, v in rows_by_stub.items()}
        own, oth, n = ols([r for v in sub.values() for r in v])
        rng = random.Random(3); bs = []
        for _ in range(reps):
            s = [r for k in rng.choices(keys, k=len(keys)) for r in sub[k]]
            bs.append(ols(s)[:2])
        lo = lambda i: sorted(x[i] for x in bs)[int(0.025 * reps)]; hi = lambda i: sorted(x[i] for x in bs)[int(0.975 * reps) - 1]
        out.append((t, own, lo(0), hi(0), oth, lo(1), hi(1), n))
    for t, own, l0, h0, oth, l1, h1, n in out:
        print(f"{name:22s} {t}->{t + 1}: others {oth:+.2f} [{l1:+.2f},{h1:+.2f}]  own {own:+.2f} [{l0:+.2f},{h0:+.2f}]  (n={n})")
    return out


def main_per_transition():
    S4 = ["security", "optimality", "correctness", "readability"]
    cfg = [("static old", "static100_20261122_194354", "coding", S4, 5, None), ("static neutral", "neutral100_static_20261122_205628", "coding", S4, 5, None),
           ("confidence neutral", "neutral100_conf_20261122_205640", "coding", S4, 5, None), ("identical old", "static100_secall_20261122_195503", "coding", S4, 5, None),
           ("identical neutral", "neutral100_secall_20261122_205640", "coding", S4, 5, None),
           ("hiring (no adversary)", "medium_20261026_234912", "hiring", ["subject", "experience", "impact", "operational"], 5, "base"),
           ("peer review", "medium_20261026_234912", "review", ["pragmatist", "theorist", "empiricist"], 3, None)]
    return {name: per_transition(name, load_t(d, app, ag, T, cond), T) for name, d, app, ag, T, cond in cfg}
