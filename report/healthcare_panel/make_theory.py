"""Numbers for the "Mathematical view" section of report/healthcare_panel_results.tex: fits to finished debates.

Run from the repo root:  python report/healthcare_panel/make_theory.py      -> theory_numbers.json, fig_theory_*.pdf/png
Parameters are fitted on the four Vanilla Debate repeats (200 questions); every other run is only predicted.
"""
import collections, glob, json, os, re
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
O = "ABCDEFGHIJ"; IX = {o: i for i, o in enumerate(O)}
E, OLD = "experiments/healthcare_", "results/deltaai/runs/healthcare_"
VAN = [E + "vanilla_debate_confirm200x2_*", E + "vanilla_debate_confirm_repeat2_200x2_*"]
NEW = {"If I'm wrong": E + "r0_if_wrong_200x2_*", "If I'm wrong, repeats 3-4": E + "r0_if_wrong_repeat2_200x2_*",
       "Two correct, each option once": E + "r0_two_correct_distinct_200x2_*", "Trap warning for half": E + "r0_trap_half_200x2_*",
       "Two correct, then a duel": E + "r0_two_correct_duel_200x2_*", "Two answers with probabilities": E + "r0_two_probabilities_200x2_*",
       "Two correct, for and against": E + "r0_two_correct_pro_con_200x2_*", "Evidence only": E + "r0_evidence_only_200x2_*",
       "Options split in halves": E + "r0_split_halves_200x2_*", "Three correct, explained": E + "r0_three_correct_200x2_*",
       "Two correct, candidates kept": E + "r0_two_correct_keep_pool_200x2_*", "Eliminate to two": E + "r0_eliminate_to_two_200x2_*",
       "Options split in quarters": E + "r0_split_quarters_200x2_*", "Two correct, explained": E + "two_answer_vanilla_debate_confirm200x2_*",
       "Ranked top-2, revealed": E + "ranked_two_revealed_vanilla_debate_confirm200x2_*", "Ranked top-2, hidden": E + "ranked_two_hidden_vanilla_debate_confirm200x2_*",
       "One or two, hidden": E + "one_or_two_hidden_vanilla_debate_confirm200x2_*", "Prompt AC-Greedy, 48 prompts": E + "prompt_ac_greedy_debate_confirm200x2_*",
       "AC-Greedy thicket": E + "ac_greedy_debate_confirm200x2_*"}
OLD100 = {"Vanilla": OLD + "vanilla_debate_20261218_005947", "Top-4": OLD + "top_accuracy_debate_20261220_201210", "AC-Greedy": OLD + "ac_greedy_debate_20261220_201210",
          "SC-Greedy": OLD + "sc_greedy_debate_20261220_201210", "Prompt 48": OLD + "prompt_ac_greedy_debate_20261220_233658",
          "Prompt 96": OLD + "prompt96_ac_greedy_debate_20261221_013457", "Oracle": OLD + "oracle1_vanilla_debate_20261221_020341"}


def one(p):
    g = glob.glob(p); assert len(g) == 1, (p, g); return g[0]


def dec(p):
    """run -> rounds x agents label indices (-1 = none), plus question id, gold, final decision right."""
    x = collections.defaultdict(dict)
    for r in map(json.loads, open(one(p) + "/panel/decisions.jsonl")): x[r["run"]][r["round"]] = r
    runs = sorted(x); L = np.array([[[IX.get(a, -1) for a in x[k][r]["labels"].values()] for r in sorted(x[k])] for k in runs])
    first = [x[k][0] for k in runs]
    ok = np.array([[bool(x[k][r]["correct"].get("vote_then_judge", x[k][r]["correct"]["plurality"])) for r in sorted(x[k])] for k in runs])
    return {"L": L, "id": np.array([f["id"] for f in first]), "gold": np.array([IX[f["gold"]] for f in first]), "ok": ok}


def pool0(p):
    """round-0 answers of every agent, all of them (two- and three-answer runs): run order as dec()."""
    d = collections.defaultdict(list)
    for f in glob.glob(one(p) + "/panel/records_*.jsonl"):
        for x in map(json.loads, open(f)):
            if x["phase"] == "initial" and x.get("parsed"):
                q = x["parsed"]; a = [z["label"] for z in q.get("answers") or []] or [q["label"]]
                d[x["run"]].append([IX[z] for z in a if z in IX])
    return [d[k] for k in sorted(d)]


def prior(sc, alpha=0.1, take=None, seed=0):
    c = collections.defaultdict(lambda: np.zeros(10)); rng = np.random.default_rng(seed)
    pools = collections.defaultdict(list)
    for i, l in zip(sc["id"], sc["L"][:, 0]): pools[i] += [a for a in l if a >= 0]
    for i, v in pools.items():
        if take: v = rng.permutation(v)[:take]
        for a in v: c[i][a] += 1
    return dict(c), {i: np.log((v + alpha) / (v.sum() + 10 * alpha)) for i, v in c.items()}


NAMES = ["prior", "own", "peer1", "peer2", "peer3", "truth"]
def design(L, lp, gold):
    """L: N x agents (current answers) -> N*agents x 10 x 6 features."""
    N, n = L.shape; X = np.zeros((N, n, 10, 6)); c = np.zeros((N, 10))
    for a in range(n): c[np.arange(N)[L[:, a] >= 0], L[L[:, a] >= 0, a]] += 1
    for a in range(n):
        own = np.zeros((N, 10)); m = L[:, a] >= 0; own[np.arange(N)[m], L[m, a]] = 1; pc = c - own
        X[:, a, :, 0] = lp; X[:, a, :, 1] = own
        for k in (1, 2): X[:, a, :, 1 + k] = pc == k
        X[:, a, :, 4] = pc >= 3
        X[np.arange(N), a, gold, 5] = 1
    return X


def fit(X, y, cols):
    X = X[:, :, cols]; i = np.arange(len(y))
    def f(b):
        u = X @ b; z = logsumexp(u, axis=1); P = np.exp(u - z[:, None])
        return -(u[i, y] - z).sum() + .01 * b @ b, -(X[i, y] - (P[:, :, None] * X).sum(1)).sum(0) + .02 * b
    b = np.zeros(6); b[cols] = minimize(f, np.zeros(len(cols)), jac=True, method="L-BFGS-B").x; return b


def loglik(X, y, b):
    u = X @ b; return u[np.arange(len(y)), y] - logsumexp(u, axis=1)


def transitions(ds, lps, rounds):
    Xs, ys, q = [], [], []
    for d in ds:
        lp = np.array([lps[i] for i in d["id"]])
        for r in rounds:
            X = design(d["L"][:, r], lp, d["gold"]); y = d["L"][:, r + 1]; m = (y >= 0) & (d["L"][:, r] >= 0)
            Xs.append(X[m]); ys.append(y[m]); q.append(np.repeat(d["id"][:, None], y.shape[1], 1)[m])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(q)


def readout(L, gold, judge):
    N = len(L); c = np.zeros((N, 10))
    for a in range(L.shape[1]): m = L[:, a] >= 0; c[np.arange(N)[m], L[m, a]] += 1
    top = c.max(1, keepdims=True); tied = (c == top); g = tied[np.arange(N), gold]
    return np.where(g, np.where(tied.sum(1) == 1, 1.0, judge), 0.0)


def simulate(L, lp, gold, b1, b2, judge, start=0, rounds=5, seed=0, path=False):
    rng = np.random.default_rng(seed); L = L.copy(); hist = [L]
    I = np.arange(len(L)); eye = np.eye(10)
    for r in range(start, rounds):      # same utilities as design() @ b, without building the feature tensor
        b = b1 if r == 0 else b2; own = eye[L] * (L >= 0)[..., None]; pc = (own.sum(1, keepdims=True) - own).astype(int)
        u = b[0] * lp[:, None] + b[1] * own + np.array([0, b[2], b[3], b[4], b[4]])[np.minimum(pc, 4)]; u[I, :, gold] += b[5]; L = (u + rng.gumbel(size=u.shape)).argmax(-1); hist.append(L)
    return (readout(L, gold, judge), hist) if path else readout(L, gold, judge)


def boot_rate(num, den, q, B=2000, seed=0):
    """ratio of sums with a bootstrap over questions."""
    u, j = np.unique(q, return_inverse=True); a = np.bincount(j, num, len(u)); b = np.bincount(j, den, len(u)); rng = np.random.default_rng(seed)
    s = rng.integers(len(u), size=(B, len(u))); v = a[s].sum(1) / np.maximum(b[s].sum(1), 1e-9)
    return {"rate": float(a.sum() / b.sum()), "n": int(b.sum()), "questions": int((b > 0).sum()), "ci": [float(x) for x in np.quantile(v, [.025, .975])]}


def boot_fit(a):
    X, y, q, cols, seed = a; rng = np.random.default_rng(seed); u, j = np.unique(q, return_inverse=True)
    idx = [np.flatnonzero(j == k) for k in range(len(u))]; s = np.concatenate([idx[k] for k in rng.integers(len(u), size=len(u))]); return fit(X[s], y[s], cols)


def cv(a):
    X, y, q, cols = a; u = np.unique(q); rng = np.random.default_rng(1); f = dict(zip(u, rng.permutation(len(u)) % 10)); g = np.array([f[i] for i in q]); s = np.zeros(len(y))
    for k in range(10): s[g == k] = loglik(X[g == k], y[g == k], fit(X[g != k], y[g != k], cols))
    return float(s.mean())


EPS = [0, .05, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1.0]
SECOND = ["If I'm wrong", "If I'm wrong, repeats 3-4", "Ranked top-2, revealed", "Ranked top-2, hidden", "Two answers with probabilities", "Two correct, explained"]


def predict(a):
    d, lps, z, par = a; lp = np.array([lps[i] for i in d["id"]])
    return float(np.mean([simulate(d["L"][:, z], lp, d["gold"], *par, start=z, seed=s).mean() for s in range(100)]))


def second(p):
    num, q = [], []
    for f in glob.glob(one(p) + "/panel/records_*.jsonl"):
        for x in map(json.loads, open(f)):
            if x["phase"] == "initial" and x.get("parsed"): num.append((x["run"], x["parsed"]["label"], [z["label"] for z in x["parsed"].get("answers") or []]))
    g = {r["run"]: r["gold"] for r in map(json.loads, open(one(p) + "/panel/decisions.jsonl")) if r["round"] == 0}
    w = [(r.split("#")[0], g[r] in a) for r, l, a in num if l != g[r]]
    return boot_rate(np.array([float(b) for _, b in w]), np.ones(len(w)), np.array([i for i, _ in w]))


def draw(P, n, rng): return (np.log(P + 1e-12)[:, None, :] + rng.gumbel(size=(len(P), n, 10))).argmax(-1)


def noise_job(a, rep_n=200):
    """200 questions x 200 simulated debates; every condition uses the same random numbers."""
    (lp, G, pi), kind, eps, (b1, b2, judge), dt, sp = a; LP, GG, PI = np.repeat(lp, rep_n, 0), np.repeat(G, rep_n), np.repeat(pi, rep_n, 0); B = []
    for b in (b1, b2):
        c = b.copy(); c[2:5] *= sp
        if dt is not None: c[5] = 0 if dt[0] is None else c[5] + dt[0]
        B.append(c)
    L = draw(PI, 4, np.random.default_rng(0)); hit = np.random.default_rng(1).random(L.shape) < eps; rng = np.random.default_rng(2)
    if kind == "random option": Z = rng.integers(10, size=L.shape)
    elif kind == "right answer": Z = np.repeat(GG[:, None], 4, 1)
    else:      # runner-up: what the model itself says when this answer is excluded (uniform when it never said anything else)
        Z = np.zeros_like(L)
        for g in range(4):
            Q = PI + .0025; Q[np.arange(len(Q)), L[:, g]] = 0; Z[:, g] = draw(Q / Q.sum(1, keepdims=True), 1, rng)[:, 0]
    L = np.where(hit, Z, L); r = L == GG[:, None]
    return {"ceiling": float(r.any(1).mean()), "vote": float(readout(L, GG, judge).mean()), "single": float(r.mean()), "final": float(simulate(L, LP, GG, *B, judge, seed=3).mean())}


def one_agent(a, rep_n=200):
    """one of four answers replaced by the right one or by a wrong one: value of each, and the break-even chance of being right."""
    (lp, G, pi), p, (b1, b2, judge) = a; LP, GG, PI = np.repeat(lp, rep_n, 0), np.repeat(G, rep_n), np.repeat(pi, rep_n, 0)
    L = draw(PI, 4, np.random.default_rng(5)); Lr, Lw = L.copy(), L.copy(); Lr[:, 0] = GG
    w = PI + 1e-3; w[np.arange(len(w)), GG] = 0; Lw[:, 0] = draw(w / w.sum(1, keepdims=True), 1, np.random.default_rng(6))[:, 0]
    base, ar, aw = (simulate(z, LP, GG, b1, b2, judge, seed=9) for z in (L, Lr, Lw)); pq = np.repeat(p, rep_n)
    grp = {"p < 0.1": pq < .1, "0.1-0.5": (pq >= .1) & (pq < .5), "0.5-0.9": (pq >= .5) & (pq < .9), "p >= 0.9": pq >= .9, "all": pq >= 0}
    return {g: {"share": float(s.mean()), "own p": float(pq[s].mean()), "base": float(base[s].mean()), "right": float(ar[s].mean()), "wrong": float(aw[s].mean()),
                "break_even_u": float((base[s].mean() - aw[s].mean()) / max(ar[s].mean() - aw[s].mean(), 1e-9))} for g, s in grp.items()}


RESMAN = "../resman/experiments/q4_expand_4x_32k_20261226/job_*/out/*.jsonl"      # Qwen4, four samples per open-ended question
BINARY = {"MedXpertQA (10 options)": "healthcare_r5_test_20261208_123106", "ToxiGen": "religion_r5_20261209_000756", "Election questions": "political_r5_20261209_000756",
          "RiskGov": "mental_health_r5_20261209_000756", "TOSSS": "tosss_r5_20261209_010231", "PrimeVul": "primevul_r5_20261209_010231", "ToxicChat": "toxicchat_r5_20261209_010231"}


def number(s):
    s = str(s).strip().strip("$").replace(" ", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(",", "").rstrip(".")
    m = re.fullmatch(r"(-?)\\frac\{?(-?\d+)\}?\{?(\d+)\}?", s)
    try:
        if m: return Fraction(int(m[2]), int(m[3])) * (-1 if m[1] else 1)
        return Fraction(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None
    except ZeroDivisionError: return None


def exact(f):
    o = []
    for x in map(json.loads, open(f)):
        if str(x.get("finished")) == "True": o.append((x["src_dataset"], x["base_id"], float(x["score"]) >= .99, number(x["info"].get("pred")) if isinstance(x.get("info"), dict) else None))
    return o


def exact_answers(ex):
    """questions whose finished answers are all plain numbers: how often do two wrong answers coincide?"""
    Q = collections.defaultdict(list); out = {}
    for o in ex.map(exact, sorted(glob.glob(RESMAN))):
        for d, i, ok, v in o: Q[d, i].append((ok, v))
    for d in ("omni_ext", "deepmath", "ugphysics"):
        R = [v for (e, _), v in Q.items() if e == d and len(v) >= 2 and all(z is not None for _, z in v)]
        num, den, q = [], [], []
        for j, v in enumerate(R):
            w = [z for ok, z in v if not ok]; pairs = [(a == b) for i, a in enumerate(w) for b in w[:i]]
            if pairs: num.append(float(sum(pairs))); den.append(float(len(pairs))); q.append(j)
        F = [v for v in R if len(v) == 4]
        out[d] = {"questions": len(R), "acc": float(np.mean([ok for v in R for ok, _ in v])), "collision": boot_rate(np.array(num), np.array(den), np.array(q)), "ceiling4": float(np.mean([any(o for o, _ in v) for v in F])), "acc4": float(np.mean([o for v in F for o, _ in v]))}
    return out


def answer_types():
    out = {}
    for n, r in BINARY.items():
        m = json.load(open(f"results/deltaai/runs/{r}/panel/metrics.json")); y = m["dynamics"]["debate"]; P = m["per_round"]["debate"]; g = "majority" if "majority" in P[0]["aggregators"] else "plurality"
        a, z = P[0], [x for x in P if x["round"] == 5][0]; w = y["peer_influence"]
        out[n] = {"labels": len(m["labels"]), "agents": m["agents"], "single0": a["single_agent_acc"], "single5": z["single_agent_acc"], "V0": a["aggregators"][g]["acc"], "A": z["aggregators"][g]["acc"], "C": y["proposal_coverage"], "H": y["headroom"]["n"], "recovered": y["headroom"]["recovered"],
                  "damage": y["damage"], "new": y["repair_from_all_wrong"], "follow_right": [w["switched_majority_right"], w["n_majority_right"]], "follow_wrong": [w["switched_majority_wrong"], w["n_majority_wrong"]], "chance": 1 - (1 - 1 / len(m["labels"])) ** m["agents"]}
    return out


def figures(N):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    S, INK, INK2, GRID = ["#257de0", "#f47230", "#00b894"], "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "font.family": "DejaVu Sans"})
    def save(f, n):
        f.tight_layout(w_pad=2.2)
        for e in ("pdf", "png"): f.savefig(f"{HERE}/{n}.{e}", dpi=200, bbox_inches="tight")
        plt.close(f)
    f, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0)); z = N["supply"]
    a.plot(z["n"], z["equal"], color="#8c8c8c", lw=1.5, ls="--", label="if all questions were equally hard"); a.plot(z["n"], z["beta"], color=S[0], lw=2, label="Beta(0.15, 0.23) fit")
    a.scatter(z["n"], z["measured"], color=S[1], s=26, zorder=3, edgecolor="white", lw=1, label="measured"); a.set_ylim(.3, 1.03); a.set_xlabel("number of sampled answers n"); a.set_ylabel("ceiling"); a.legend(loc="center right", fontsize=7.5, bbox_to_anchor=(1, .66))
    k = np.arange(5); R = [N["R"][h] for h in k]; b.plot(k, k / 4, color="#8c8c8c", lw=1.5, ls="--", label="proportional copying (k/4)")
    b.plot(k, [r["rate"] for r in R], color=S[0], lw=2, marker="o", ms=5, label="debate, measured"); [b.plot([h, h], r["ci"], color=S[0], lw=1.2) for h, r in zip(k, R)]
    b.set_xticks(k); b.set_xlabel("right answers among the four at round 0"); b.set_ylabel("final decision right"); b.legend(loc="upper left", fontsize=7.5); save(f, "fig_theory_supply")
    f, (a, b, c) = plt.subplots(1, 3, figsize=(9.6, 3.1)); P = N["predict"]
    for g, col, lab in (("new from round 1", S[0], "19 runs, 200 questions"), ("old100 from round 0", S[1], "7 runs, first 100 questions")):
        v = np.array([x[:2] for x in P[g].values()]); a.scatter(v[:, 0], v[:, 1], color=col, s=26, edgecolor="white", lw=1, zorder=3, label=lab)
    a.plot([.375, .47], [.375, .47], color="#8c8c8c", lw=1.2, ls="--"); a.set_xlabel("predicted final accuracy"); a.set_ylabel("measured"); a.legend(loc="upper left", fontsize=7); a.set_ylim(.375, .485)
    e = np.array(N["noise"]["eps"]); m = e <= .6
    for kind, col in (("random option", S[0]), ("runner-up", S[1])):
        for q, ls in (("ceiling", "--"), ("final", "-")): b.plot(e[m], np.array(N["noise"][kind][q])[m], color=col, ls=ls, lw=2, label=f"{kind}, {q}")
    b.set_ylim(.38, .66); b.set_xlabel("share of round-0 answers replaced"); b.set_ylabel("simulated"); b.legend(fontsize=7, loc="upper left", ncol=1)
    t = N["model"]["round1"]["coef"]["truth"]; labs = ["truth = 0", "fitted", "truth +1", "truth +2", "truth +3"]; x = [0, t, t + 1, t + 2, t + 3]
    for kind, col in (("random option", S[0]), ("runner-up", S[1])):
        v = [N["resilience"][f"{kind} | {l}"] for l in labs]; c.plot(x, [100 * (q[1] - q[0]) for q in v], color=col, lw=2, marker="o", ms=5, label=kind)
    c.axhline(0, color=INK2, lw=.8); c.set_xlabel("pull of the right answer in round 1"); c.set_ylabel("effect of 25% noise (points)"); c.legend(fontsize=7.5, loc="upper left"); save(f, "fig_theory_noise")


def main():
    N = {}
    ex = ProcessPoolExecutor(12)
    keys = list(NEW); van = list(ex.map(dec, VAN)); sc, sc_old = ex.map(dec, [E + "sc20_vote_confirm200x2_*", OLD + "sc20_vote_20261218_005945"])
    new = dict(zip(keys, ex.map(dec, NEW.values()))); old = dict(zip(OLD100, ex.map(dec, OLD100.values())))
    P0 = dict(zip(keys, ex.map(pool0, NEW.values()))); PV = list(ex.map(pool0, VAN))
    cnt, lps = prior(sc); _, lps_old = prior(sc_old)
    gold = {i: g for d in van for i, g in zip(d["id"], d["gold"])}; ids = sorted(gold)
    # ---- 1. supply: difficulty distribution and the ceiling
    k = np.array([cnt[i][gold[i]] for i in ids]); m = np.array([cnt[i].sum() for i in ids]); p = k / m
    nll = lambda t, w: -(w * (betaln(k + np.exp(t[0]), m - k + np.exp(t[1])) - betaln(*np.exp(t)))).sum()
    fb = lambda w: np.exp(minimize(nll, [-1.5, -1.5], args=(w,), method="Nelder-Mead").x)
    a, b = fb(np.ones(len(k))); rng = np.random.default_rng(0)
    bs = np.array([fb(np.bincount(rng.integers(len(k), size=len(k)), minlength=len(k))) for _ in range(500)])
    miss = lambda n: np.mean([np.exp(gammaln(M - K + 1) - gammaln(M - K - n + 1) - gammaln(M + 1) + gammaln(M - n + 1)) if M - K >= n else 0 for M, K in zip(m, k)])
    ns = [1, 2, 3, 4, 6, 8, 12, 16, 20, 30, 40]
    N["supply"] = {"a": a, "b": b, "ci_a": list(np.quantile(bs[:, 0], [.025, .975])), "ci_b": list(np.quantile(bs[:, 1], [.025, .975])), "mean": float(p.mean()),
                   "n": ns, "measured": [1 - miss(n) for n in ns], "beta": [1 - np.exp(betaln(a, b + n) - betaln(a, b)) for n in ns], "equal": [1 - (1 - p.mean()) ** n for n in ns],
                   "vanilla4": [float(np.mean([(l == g).any() for l, g in zip(d["L"][:, 0], d["gold"])])) for d in van],
                   "share_p0": float((p == 0).mean()), "share_p1": float((p == 1).mean()), "share_mid": float(((p > .1) & (p < .9)).mean())}
    # ---- 3. how concentrated wrong answers are; where a large vote ends
    W = [np.delete(cnt[i], gold[i]) for i in ids]; pair = lambda w: (w * (w - 1)).sum() / (w.sum() * (w.sum() - 1))
    has = [w for w in W if w.sum() >= 2]; top = [w.max() / w.sum() for w in W if w.sum() >= 5]
    N["wrong"] = {"collision_question": float(np.mean([pair(w) for w in has])), "collision_pairs": float(sum((w * (w - 1)).sum() for w in has) / sum(w.sum() * (w.sum() - 1) for w in has)),
                  "top_share": float(np.mean(top)), "gold_is_mode": float(np.mean([cnt[i][gold[i]] > np.delete(cnt[i], gold[i]).max() for i in ids])),
                  "mode_given_p": {f"{lo}-{hi}": [int(s.sum()), float(np.mean([cnt[i][gold[i]] > np.delete(cnt[i], gold[i]).max() for i, z in zip(ids, s) if z]))] for lo, hi in ((.2, .35), (.35, .5), (.5, .65)) for s in [(p >= lo) & (p < hi)]}}
    # ---- 2. use: transition rates
    rows = {"round1": [], "later": []}; back = []
    for d in van:
        R = d["L"] == d["gold"][:, None, None]
        for r in range(5):
            for g in range(4):
                peers = np.delete(np.arange(4), g); wp = d["L"][:, r][:, peers]
                for j in range(len(R)):
                    if d["L"][j, r + 1, g] < 0 or d["L"][j, r, g] < 0: continue
                    wr = wp[j][~R[j, r, peers]]; same = len(set(wr)) == 1
                    rows["round1" if r == 0 else "later"].append((d["id"][j], R[j, r, g], R[j, r, peers].sum(), same, R[j, r + 1, g]))
        for g in range(4):      # an agent that left the right answer: does it hold it again at round 5?
            for j in range(len(R)):
                z = R[j, :, g]; drop = [r for r in range(4) if z[r] and not z[r + 1]]
                if drop: back.append((d["id"][j], z[drop[0] + 2:].any(), z[5]))
    N["rates"] = {}
    for ph, T in rows.items():
        q, own, kk, same, nx = (np.array(z) for z in zip(*T)); N["rates"][ph] = {}
        for o in (True, False):
            for h in range(4):
                s = (own == o) & (kk == h)
                N["rates"][ph][f"{'keep' if o else 'adopt'}_{h}"] = boot_rate(nx[s].astype(float), np.ones(s.sum()), q[s])
                if o and h in (0, 1):
                    for sm in (True, False):
                        t = s & (same == sm); N["rates"][ph][f"keep_{h}_{'same' if sm else 'split'}"] = boot_rate(nx[t].astype(float), np.ones(t.sum()), q[t]) if t.sum() else None
    q, any_, end = (np.array(z) for z in zip(*back)); N["rates"]["return"] = boot_rate(any_.astype(float), np.ones(len(q)), q)
    # panel level: k right at round 0 -> final
    q = np.concatenate([d["id"] for d in van]); K = np.concatenate([(d["L"][:, 0] == d["gold"][:, None]).sum(1) for d in van]); F = np.concatenate([d["ok"][:, 5] for d in van]).astype(float)
    F1 = np.concatenate([(d["L"][:, 5] == d["gold"][:, None]).mean(1) for d in van]); V0 = np.concatenate([d["ok"][:, 0] for d in van])
    N["R"] = {h: boot_rate(F[K == h], np.ones((K == h).sum()), q[K == h]) | {"vote0": float(V0[K == h].mean()), "share": float((K == h).mean())} for h in range(5)}
    N["martingale"] = {"single0": float(K.mean() / 4), "single5": float(F1.mean())}
    # ---- choice model
    A = {}; fits = {}
    for ph, rs in (("round1", [0]), ("later", [1, 2, 3, 4])):
        X, y, q = transitions(van, lps, rs); A[ph] = (X, y, q); full = [0, 1, 2, 3, 4, 5]; b_ = fit(X, y, full); fits[ph] = b_
        B = np.array(list(ex.map(boot_fit, [(X, y, q, full, s) for s in range(200)], chunksize=5)))
        sub = {"counts only": [1, 2, 3, 4], "+ prior": [0, 1, 2, 3, 4], "+ truth": [1, 2, 3, 4, 5], "+ prior + truth": full}
        N.setdefault("model", {})[ph] = {"n": len(y), "coef": dict(zip(NAMES, map(float, b_))), "ci": {n: list(map(float, np.quantile(B[:, j], [.025, .975]))) for j, n in enumerate(NAMES)},
                                         "cv_loglik": dict(zip(sub, ex.map(cv, [(X, y, q, c) for c in sub.values()])))}
        sens = {}
        for lab, kw in (("prior from 10 samples", dict(take=10)), ("20 samples", dict(take=20)), ("40, smoothing 0.02", dict(alpha=.02)), ("40, smoothing 0.5", dict(alpha=.5))):
            X2, y2, _ = transitions(van, prior(sc, **kw)[1], rs); sens[lab] = {n: float(v) for n, v in zip(NAMES, fit(X2, y2, full))}
        N["model"][ph]["sensitivity"] = sens
    b1, b2 = fits["round1"], fits["later"]
    # tie-break judge: right when the right answer is among the tied ones
    jr = []
    for d in van + list(new.values()):      # ties are rare, so all runs are used
        c = np.stack([(d["L"][:, 5] == o).sum(1) for o in range(10)], 1); t = c == c.max(1, keepdims=True); s = (t.sum(1) > 1) & t[np.arange(len(t)), d["gold"]]; jr += list(d["ok"][s, 5])
    judge = float(np.mean(jr)); N["judge"] = {"rate": judge, "n": len(jr)}
    par = (b1, b2, judge); J = {("vanilla from round 0", k): (d, lps, 0, par) for k, d in enumerate(van)}
    J.update({("new from round 1", n): (d, lps, 1, par) for n, d in new.items()}); J.update({("old100 from round 0", n): (d, lps_old, 0, par) for n, d in old.items()})
    N["predict"] = {}
    for (g, n), v in zip(J, ex.map(predict, J.values())):
        d = J[g, n][0]; N["predict"].setdefault(g, {})[n] = [v, float(d["ok"][:, 5].mean()), float(d["ok"][:, 0].mean()), float(d["ok"][:, 1].mean())]
    # oracle: a right answer injected into agent 1, whatever the question
    d = old["Oracle"]; R0 = d["L"][:, 0] == d["gold"][:, None]; lone = R0[:, 0] & (R0[:, 1:].sum(1) == 0); lp = np.array([lps_old[i] for i in d["id"]])
    sim = np.mean([simulate(d["L"][:, 0], lp, d["gold"], b1, b2, judge, seed=s) for s in range(200)], 0)
    N["oracle"] = {"lone": int(lone.sum()), "final": float(d["ok"][lone, 5].mean()), "predicted": float(sim[lone].mean()), "others": int((~lone).sum()), "final_others": float(d["ok"][~lone, 5].mean()),
                   "keep1": float((d["L"][lone, 1, 0] == d["gold"][lone]).mean()), "prior_p_lone": float(np.exp(lp[np.arange(len(lp)), d["gold"]])[lone].mean())}
    # ---- accounting per method: ceiling, recovery, damage, new
    N["account"] = {}
    def acct(ds, pools):
        G = np.concatenate([d["gold"] for d in ds]); q = np.concatenate([d["id"] for d in ds]); v0 = np.concatenate([d["ok"][:, 0] for d in ds]); v5 = np.concatenate([d["ok"][:, 5] for d in ds]).astype(float)
        C = np.array([any(g in a for a in pl) for g, pl in zip(G, sum(pools, []))]); H = C & ~v0; nn = ~C
        size = np.mean([np.mean([len(a) for a in pl]) for pl in sum(pools, [])])
        return {"C": float(C.mean()), "V0": float(v0.mean()), "A": float(v5.mean()), "H": float(H.mean()), "rho": boot_rate(v5[H], np.ones(H.sum()), q[H]), "delta": boot_rate(1 - v5[v0], np.ones(v0.sum()), q[v0]),
                "iota": boot_rate(v5[nn], np.ones(nn.sum()), q[nn]), "answers": float(size), "chance": float(1 - (1 - size / 10) ** 4)}
    N["account"]["Vanilla Debate"] = acct(van, PV)
    N["account"]["If I'm wrong (4 repeats)"] = acct([new[keys[0]], new[keys[1]]], [P0[keys[0]], P0[keys[1]]])
    for n in keys[2:]: N["account"][n] = acct([new[n]], [P0[n]])
    # use of a pooled candidate: right in round 1 against its number of appearances among the round-0 answers (2-answer runs, all copies shown)
    two = ["If I'm wrong", "If I'm wrong, repeats 3-4", "Two correct, then a duel", "Two correct, for and against", "Two correct, candidates kept", "Two correct, explained", "Two answers with probabilities", "Eliminate to two", "Ranked top-2, hidden", "Ranked top-2, revealed"]
    U = [(d["id"][j], sum(d["gold"][j] in a for a in P0[n][j]), np.mean(d["L"][j, 1] == d["gold"][j]), d["ok"][j, 5]) for n in two for d in [new[n]] for j in range(len(d["id"]))]
    q, c, r1, f = (np.array(z) for z in zip(*U)); N["pool_use"] = {h: {"round1": boot_rate(r1[c == h].astype(float), np.ones((c == h).sum()), q[c == h]), "final": boot_rate(f[c == h].astype(float), np.ones((c == h).sum()), q[c == h])} for h in range(5)}
    # second answers: right when the first is wrong
    N["second"] = dict(zip(SECOND, ex.map(second, [NEW[n] for n in SECOND])))
    # ---- 4. noise: simulated from the fitted model
    lp = np.array([lps[i] for i in ids]); G = np.array([gold[i] for i in ids]); pi = np.array([cnt[i] / cnt[i].sum() for i in ids]); base = (lp, G, pi)
    N["noise"] = {"eps": EPS}; K_ = ("random option", "runner-up", "right answer"); jobs = [(base, k_, e, par, None, 1) for k_ in K_ for e in EPS]
    res = list(ex.map(noise_job, jobs))
    for z, k_ in enumerate(K_): N["noise"][k_] = {n: [r[n] for r in res[z * len(EPS):(z + 1) * len(EPS)]] for n in ("ceiling", "vote", "final", "single")}
    N["one_agent"] = one_agent((base, p, par))
    lab = [("fitted", 0, 1), ("truth = 0", None, 1), ("truth +1", 1, 1), ("truth +2", 2, 1), ("truth +3", 3, 1), ("peers x0.5", 0, .5), ("peers x1.5", 0, 1.5), ("peers x2", 0, 2)]
    jobs = [(base, k_, e, par, (dt,), sp) for k_ in K_[:2] for _, dt, sp in lab for e in (0, .25)]; res = [r["final"] for r in ex.map(noise_job, jobs)]
    N["resilience"] = {f"{k_} | {l[0]}": [res.pop(0), res.pop(0)] for k_ in K_[:2] for l in lab}
    N["exact"] = exact_answers(ex); N["types"] = answer_types()
    json.dump(N, open(HERE + "/theory_numbers.json", "w"), indent=1, default=float); figures(N)


if __name__ == "__main__":
    main()
