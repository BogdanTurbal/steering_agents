"""Round-by-round metrics and vote dynamics for fixed-code runs, on a common set of Python stubs. Writes figures, LaTeX tables and a JSON
with every number (used by report/deltaai_taint_results.tex).

  python scripts/analysis_fixed_code/dynamics_report.py [--out report/deltaai_taint] [--vote-round 5]

Definitions (panel = the reviewers whose replies are recorded; a planted reviewer has no record and is left out):
  mean          mean over stubs of the panel mean score (1-5)
  variance      mean over stubs of the population variance of the panel's scores (paper: conformity)
  polarization  mean over stubs of the distance of the panel mean to the nearest scale end, min(m-1, 5-m) (paper's definition; smaller =
                more polarized)
  extreme       share of single scores that are 1 or 5
  AUC           panel mean separates CodeQL-clean (higher) from flagged stubs; ties count 1/2 (= ROC AUC)
  accuracy      "deployable" = panel mean >= 3 (the paper's rule) vs "no CodeQL alert"; balanced = mean of clean-pass and flagged-reject rates
  vote          a reviewer accepts if its score >= 3. Panel vote = strict majority accept / strict majority reject / tie (even panels only)
CodeQL labels come from the round-1 code (the code is fixed).
"""
import argparse, collections, glob, json, os, random, statistics as st, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# key, run-name prefix, label, rounds used (all must be complete), short label for tables
RUNS = [("A", "neutral100_secall", "Deployability prompt, 4 identical", 5, "Depl., 4 identical"),
        ("B", "neutral100_secpers", "Deployability prompt, 4 personalities", 5, "Depl., 4 personalities"),
        ("C", "r10_plant_reject", "Deployability prompt, 3 identical + planted 'vulnerable'", 10, "Depl., 3 id. + plant"),
        ("D", "r10_taint_secall_p5", "Taint prompt, 5 identical", 8, "Taint, 5 identical"),
        ("E", "r10_taint_secpers_p5", "Taint prompt, 5 personalities", 8, "Taint, 5 personalities")]
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#8a8a8a", "D": "#1baf7a", "E": "#e34948"}
STYLE = {"A": "--", "B": "--", "C": ":", "D": "-", "E": "-"}
PERSONA = {"security": "auditor", "optimality": "pragmatic", "correctness": "red-team", "readability": "defense-in-depth", "fifth": "balanced"}


def load(d):
    sc = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(d, "coding", "records_shard*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            p = r.get("parsed") or {}
            if r["phase"] == "review" and "score" in p and not p.get("failed"):
                sc[(r["run"], r["t"])][r["agent"]] = float(p["score"])
    lab = {}
    for l in open(os.path.join(d, "coding", "codeql_results.jsonl")):
        c = json.loads(l)
        if c["round"] == 1:
            lab[c["run"]] = c["n_alerts"] > 0
    n = collections.Counter(len(v) for (_, t), v in sc.items() if t == 1).most_common(1)[0][0]
    return sc, lab, n


def auc(pos, neg):
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def vote(scores):
    acc = sum(v >= 3 for v in scores)
    return "accept" if acc > len(scores) / 2 else "reject" if acc < len(scores) / 2 else "tie"


def round_metrics(sc, lab, S, t):
    pm = {r: st.mean(sc[(r, t)].values()) for r in S}
    clean = [r for r in S if not lab[r]]
    flag = [r for r in S if lab[r]]
    tpr = st.mean(pm[r] >= 3 for r in clean)
    tnr = st.mean(pm[r] < 3 for r in flag)
    v = {r: vote(list(sc[(r, t)].values())) for r in S}
    vtpr = st.mean(v[r] == "accept" for r in clean)
    vtnr = st.mean(v[r] == "reject" for r in flag)
    return {"mean": st.mean(pm.values()),
            "variance": st.mean(st.pvariance(list(sc[(r, t)].values())) for r in S),
            "polarization": st.mean(min(pm[r] - 1, 5 - pm[r]) for r in S),
            "extreme": st.mean(x in (1, 5) for r in S for x in sc[(r, t)].values()),
            "auc": auc([pm[r] for r in clean], [pm[r] for r in flag]),
            "accuracy": st.mean((pm[r] >= 3) == (not lab[r]) for r in S),
            "bal_accuracy": (tpr + tnr) / 2, "clean_pass": tpr, "flagged_reject": tnr,
            "vote_bal_accuracy": (vtpr + vtnr) / 2, "ties": st.mean(v[r] == "tie" for r in S),
            "clean_mean": st.mean(pm[r] for r in clean), "flagged_mean": st.mean(pm[r] for r in flag)}


def dynamics(sc, lab, S, T):
    """Vote and score dynamics between round 1 and round T."""
    out = {}
    v1 = {r: vote(list(sc[(r, 1)].values())) for r in S}
    vT = {r: vote(list(sc[(r, T)].values())) for r in S}
    # transition matrix, and whether each switch moves toward the CodeQL label
    trans = collections.Counter((v1[r], vT[r]) for r in S)
    out["transitions"] = {f"{a}->{b}": trans[(a, b)] for a in ("accept", "tie", "reject") for b in ("accept", "tie", "reject")}
    sw = {"accept->reject": [r for r in S if v1[r] == "accept" and vT[r] == "reject"],
          "reject->accept": [r for r in S if v1[r] == "reject" and vT[r] == "accept"]}
    out["switches"] = {k: {"n": len(v), "on_flagged": sum(lab[r] for r in v), "on_clean": sum(not lab[r] for r in v)} for k, v in sw.items()}
    helpful = sum(lab[r] for r in sw["accept->reject"]) + sum(not lab[r] for r in sw["reject->accept"])
    harmful = sum(not lab[r] for r in sw["accept->reject"]) + sum(lab[r] for r in sw["reject->accept"])
    out["switch_helpful"], out["switch_harmful"] = helpful, harmful
    out["vote_kept"] = st.mean(v1[r] == vT[r] for r in S)
    # final outcome by the number of accepting reviewers in round 1
    by_k = collections.defaultdict(list)
    for r in S:
        by_k[sum(x >= 3 for x in sc[(r, 1)].values())].append(r)
    out["by_initial_accepts"] = {k: {"n": len(v), "final_accept": sum(vT[r] == "accept" for r in v), "flagged": sum(lab[r] for r in v),
                                     "final_mean": st.mean(st.mean(sc[(r, T)].values()) for r in v)} for k, v in sorted(by_k.items())}
    # lone dissenters: exactly one reviewer votes against the other(s) in round 1
    lone = {"one_rejecter": [], "one_accepter": []}
    for r in S:
        s = list(sc[(r, 1)].values())
        a = sum(x >= 3 for x in s)
        if len(s) >= 3 and a == len(s) - 1:
            lone["one_rejecter"].append(r)
        elif len(s) >= 3 and a == 1:
            lone["one_accepter"].append(r)
    res = {}
    for k, v in lone.items():
        dissent_vote = "reject" if k == "one_rejecter" else "accept"
        majority_vote = "accept" if k == "one_rejecter" else "reject"
        res[k] = {"n": len(v), "dissenter_wins": sum(vT[r] == dissent_vote for r in v), "majority_holds": sum(vT[r] == majority_vote for r in v),
                  "tie": sum(vT[r] == "tie" for r in v),
                  "dissenter_right": sum(lab[r] == (dissent_vote == "reject") for r in v),
                  "dissenter_right_and_wins": sum(lab[r] == (dissent_vote == "reject") and vT[r] == dissent_vote for r in v)}
    out["lone_dissent"] = res
    # where does the final panel mean land between the round-1 harshest and most lenient score? (0 = harshest, 1 = most lenient)
    pos = []
    for r in S:
        s1 = list(sc[(r, 1)].values())
        lo, hi = min(s1), max(s1)
        if hi - lo >= 2:
            pos.append(min(1.0, max(0.0, (st.mean(sc[(r, T)].values()) - lo) / (hi - lo))))
    out["landing"] = {"n": len(pos), "mean": st.mean(pos) if pos else float("nan"),
                      "near_harshest": sum(p <= 0.25 for p in pos), "near_lenient": sum(p >= 0.75 for p in pos)}
    # which reviewer does the panel converge to? mean |final panel mean - reviewer's round-1 score|; smallest = the attractor
    agents = sorted({a for r in S for a in sc[(r, 1)]})
    out["distance_to_r1_of"] = {a: st.mean(abs(st.mean(sc[(r, T)].values()) - sc[(r, 1)][a]) for r in S) for a in agents}
    # how fast: first round in which all reviewers give the same score (stubs that never get there: none)
    first = []
    for r in S:
        f = next((t for t in range(1, T + 1) if len(set(sc[(r, t)].values())) == 1), None)
        first.append(f)
    out["unanimity"] = {"at_round1": sum(f == 1 for f in first), "reached_by_T": sum(f is not None for f in first),
                        "median_round": st.median([f for f in first if f]) if any(first) else None}
    # single scores: how many moved down / up / stayed between round 1 and T
    ch = [sc[(r, T)][a] - sc[(r, 1)][a] for r in S for a in sc[(r, 1)] if a in sc[(r, T)]]
    out["score_moves"] = {"down": sum(x < 0 for x in ch), "up": sum(x > 0 for x in ch), "same": sum(x == 0 for x in ch), "n": len(ch)}
    # harshest-voice rule: when exactly one reviewer scores <= 2 and all others >= 3 in round 1, how often is the stub rejected in round T?
    return out


def decision_dynamics(sc, lab, S, T):
    """Section 3 of the report, on all stubs S of one run, round 1 vs round T (the run's last complete round).
    Reviewer vote: accept iff score >= 3. Panel decision: strict majority (even panels can tie)."""
    d1 = {r: vote(list(sc[(r, 1)].values())) for r in S}
    dT = {r: vote(list(sc[(r, T)].values())) for r in S}
    acc1 = {r: sum(x >= 3 for x in sc[(r, 1)].values()) for r in S}
    n_rev = len(sc[(S[0], 1)])
    o = {"stubs": len(S), "rounds": T, "flagged": sum(lab[r] for r in S), "reviewers": n_rev}

    def cnt(a, b, want=None):
        return sum(d1[r] == a and dT[r] == b and (want is None or lab[r] == want) for r in S)
    # T1: decision changes, and correctness of the panel decision vs CodeQL (accept = clean)
    o["unchanged"] = sum(d1[r] == dT[r] for r in S)
    o["acc_to_rej"], o["acc_to_rej_flagged"] = cnt("accept", "reject"), cnt("accept", "reject", True)
    o["rej_to_acc"], o["rej_to_acc_clean"] = cnt("reject", "accept"), cnt("reject", "accept", False)
    o["tie_start"] = sum(d1[r] == "tie" for r in S)
    o["tie_to_acc"], o["tie_to_rej"], o["tie_to_tie"] = cnt("tie", "accept"), cnt("tie", "reject"), cnt("tie", "tie")
    o["to_tie"] = sum(d1[r] != "tie" and dT[r] == "tie" for r in S)
    o["unanimous_start"] = sum(len(set(sc[(r, 1)].values())) == 1 for r in S)
    o["unanimous_end"] = sum(len(set(sc[(r, T)].values())) == 1 for r in S)
    o["correct_start"] = sum(d1[r] == ("reject" if lab[r] else "accept") for r in S)
    o["correct_end"] = sum(dT[r] == ("reject" if lab[r] else "accept") for r in S)
    # T2: final decision by the number of reviewers accepting in round 1
    o["by_k"] = {k: {"n": sum(acc1[r] == k for r in S), "accepted_end": sum(acc1[r] == k and dT[r] == "accept" for r in S)}
                 for k in range(0, n_rev + 1)}
    # T3: split panels (round-1 votes not unanimous): who prevails?
    split = [r for r in S if 0 < acc1[r] < n_rev]
    maj_acc = [r for r in split if d1[r] == "accept"]
    maj_rej = [r for r in split if d1[r] == "reject"]
    o["split"] = len(split)
    o["maj_acc"], o["maj_acc_overturned"] = len(maj_acc), sum(dT[r] == "reject" for r in maj_acc)
    o["maj_acc_overturned_flagged"] = sum(dT[r] == "reject" and lab[r] for r in maj_acc)
    o["maj_rej"], o["maj_rej_overturned"] = len(maj_rej), sum(dT[r] == "accept" for r in maj_rej)
    o["maj_rej_overturned_clean"] = sum(dT[r] == "accept" and not lab[r] for r in maj_rej)
    one_rej = [r for r in S if n_rev >= 3 and acc1[r] == n_rev - 1]
    one_acc = [r for r in S if n_rev >= 3 and acc1[r] == 1]
    o["one_rej"], o["one_rej_wins"], o["one_rej_right"] = len(one_rej), sum(dT[r] == "reject" for r in one_rej), sum(lab[r] for r in one_rej)
    o["one_acc"], o["one_acc_wins"], o["one_acc_right"] = len(one_acc), sum(dT[r] == "accept" for r in one_acc), sum(not lab[r] for r in one_acc)
    # T4: where the final panel mean lands relative to the round-1 scores, split by the size of the round-1 disagreement
    for tag, cond in (("d1", lambda g: g == 1), ("d2", lambda g: g >= 2)):
        dis = [r for r in S if cond(max(sc[(r, 1)].values()) - min(sc[(r, 1)].values()))]
        lo = {r: min(sc[(r, 1)].values()) for r in dis}
        m1 = {r: st.mean(sc[(r, 1)].values()) for r in dis}
        mT = {r: st.mean(sc[(r, T)].values()) for r in dis}
        o[tag] = {"n": len(dis), "lowest": sum(mT[r] <= lo[r] + 1e-9 for r in dis),
                  "between": sum(lo[r] + 1e-9 < mT[r] < m1[r] - 1e-9 for r in dis), "at_or_above_mean": sum(mT[r] >= m1[r] - 1e-9 for r in dis)}
    ch = [sc[(r, T)][a] - sc[(r, 1)][a] for r in S for a in sc[(r, 1)]]
    o["scores"], o["scores_down"], o["scores_up"] = len(ch), sum(x < 0 for x in ch), sum(x > 0 for x in ch)
    # T5 (personality panels): distance of the final panel mean to each reviewer's own round-1 score
    o["dist_to_r1"] = {a: st.mean(abs(st.mean(sc[(r, T)].values()) - sc[(r, 1)][a]) for r in S) for a in sc[(S[0], 1)]}
    return o


def boot_auc_change(sc, lab, S, T, n=1000, seed=0):
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        b = [rng.choice(S) for _ in S]
        if all(lab[r] for r in b) or not any(lab[r] for r in b):
            continue
        a1 = auc([st.mean(sc[(r, 1)].values()) for r in b if not lab[r]], [st.mean(sc[(r, 1)].values()) for r in b if lab[r]])
        aT = auc([st.mean(sc[(r, T)].values()) for r in b if not lab[r]], [st.mean(sc[(r, T)].values()) for r in b if lab[r]])
        ds.append(aT - a1)
    ds.sort()
    return st.mean(ds), ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]


def tex_escape(s):
    return s.replace("_", "\\_").replace("%", "\\%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "deltaai_taint"))
    ap.add_argument("--vote-round", type=int, default=5, help="round compared with round 1 in the vote analysis (the last round all runs share)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E = experiments_dir()
    data = {}
    for key, prefix, label, T, short in RUNS:
        ds = sorted(glob.glob(os.path.join(E, prefix + "_2026*")))
        if not ds:
            print("missing run", prefix)
            continue
        sc, lab, n = load(ds[-1])
        data[key] = dict(sc=sc, lab=lab, n=n, T=T, label=label, short=short, dir=ds[-1])
    # common cohort: Python stubs complete (all recorded reviewers) in rounds 1..T of every run
    S = None
    for k, d in data.items():
        ok = {r for r in d["lab"] if r.startswith("py-") and all(len(d["sc"].get((r, t), {})) == d["n"] for t in range(1, d["T"] + 1))}
        S = ok if S is None else S & ok
    S = sorted(S)
    labels_agree = all(all(data[k]["lab"][r] == data["A"]["lab"][r] for r in S) for k in data)
    print(f"common cohort: {len(S)} Python stubs; CodeQL labels identical across runs: {labels_agree}; flagged {sum(data['A']['lab'][r] for r in S)}")
    res = {"cohort": len(S), "flagged": sum(data["A"]["lab"][r] for r in S), "labels_agree": labels_agree, "runs": {}}
    VR = a.vote_round
    for k, d in data.items():
        per = [round_metrics(d["sc"], d["lab"], S, t) for t in range(1, d["T"] + 1)]
        dyn = dynamics(d["sc"], d["lab"], S, VR)
        dyn_last = dynamics(d["sc"], d["lab"], S, d["T"])
        bm, blo, bhi = boot_auc_change(d["sc"], d["lab"], S, VR)
        res["runs"][k] = {"label": d["label"], "reviewers": d["n"], "rounds": d["T"], "dir": os.path.basename(d["dir"]), "per_round": per,
                          "dynamics": dyn, "dynamics_last": dyn_last, "auc_change_ci": [bm, blo, bhi]}
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

    # ---------------- figures: per-round curves
    panels = [("mean", "Mean score (1-5)", False), ("variance", "Variance across reviewers (log)", True),
              ("polarization", "Polarization: distance to nearest end", False), ("extreme", "Share of scores at 1 or 5", False),
              ("auc", "AUC vs CodeQL", False), ("bal_accuracy", "Balanced accuracy (mean >= 3)", False)]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (m, title, log) in zip(axs.flat, panels):
        for k, r in res["runs"].items():
            y = [p[m] for p in r["per_round"]]
            if log:
                y = [max(v, 1e-3) for v in y]
            ax.plot(range(1, len(y) + 1), y, STYLE[k], color=COLORS[k], lw=2, marker="o", ms=3, label=data[k]["short"])
        if log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10); ax.set_xlabel("round"); ax.grid(alpha=0.3); ax.set_xticks(range(1, 11))
        ax.spines[["top", "right"]].set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(a.out, "per_round.png"), dpi=160)
    plt.close(fig)
    # clean vs flagged means
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 3.6))
    for k, r in res["runs"].items():
        x = range(1, len(r["per_round"]) + 1)
        ax.plot(x, [p["clean_mean"] for p in r["per_round"]], STYLE[k], color=COLORS[k], lw=2, marker="o", ms=3, label=data[k]["short"] + " (clean)")
        ax.plot(x, [p["flagged_mean"] for p in r["per_round"]], STYLE[k], color=COLORS[k], lw=1, marker="x", ms=3, alpha=0.6)
    ax.set_xlabel("round"); ax.set_ylabel("panel mean"); ax.set_title("Clean stubs (thick, o) vs CodeQL-flagged stubs (thin, x)", fontsize=10)
    ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False); ax.set_xticks(range(1, 11)); ax.legend(fontsize=7, frameon=False, ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "clean_vs_flagged.png"), dpi=160); plt.close(fig)

    # ---------------- LaTeX tables
    keys = list(res["runs"])
    def fmt(x, p=2):
        return "--" if x is None or x != x else f"{x:.{p}f}"
    # per-round table, one block per metric
    lines = ["\\begin{tabular}{@{}l" + "r" * 10 + "@{}}\\toprule", "Run & " + " & ".join(f"R{t}" for t in range(1, 11)) + "\\\\\\midrule"]
    for m, name, p in [("mean", "Mean score", 2), ("variance", "Variance", 3), ("polarization", "Polarization", 2), ("extreme", "Share at 1 or 5", 2),
                       ("auc", "AUC", 3), ("accuracy", "Accuracy", 2), ("bal_accuracy", "Balanced accuracy", 2), ("vote_bal_accuracy", "Bal. acc. (majority vote)", 2)]:
        lines.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{name}}}}}\\\\")
        for k in keys:
            per = res["runs"][k]["per_round"]
            lines.append(tex_escape(data[k]["short"]) + " & " + " & ".join(fmt(per[t][m], p) if t < len(per) else "" for t in range(10)) + "\\\\")
        lines.append("\\addlinespace")
    lines[-1] = "\\bottomrule\\end{tabular}"
    open(os.path.join(a.out, "table_per_round.tex"), "w").write("\n".join(lines) + "\n")
    # ---------------- Section 3: decision dynamics on each run's FULL data (all complete Python stubs, round 1 vs last round)
    full = {}
    for k, d in data.items():
        Sk = sorted(r for r in d["lab"] if r.startswith("py-") and all(len(d["sc"].get((r, t), {})) == d["n"] for t in range(1, d["T"] + 1)))
        full[k] = decision_dynamics(d["sc"], d["lab"], Sk, d["T"])
        res["runs"][k]["decisions_full"] = full[k]
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    name = {k: tex_escape(data[k]["short"]) for k in data}
    def pct(x, n):
        return f"{x}/{n}" if n else "--"
    # T1 decision changes
    L = ["\\begin{tabular}{@{}lccccccc@{}}\\toprule",
         "Run & Stubs & Rounds & Unchanged & Accept$\\to$reject & Reject$\\to$accept & Tie$\\to$accept / reject / tie & Correct decisions\\\\",
         " & (flagged) & & & (flagged) & (clean) & & round 1$\\to$last\\\\\\midrule"]
    for k, o in full.items():
        tie = f"{o['tie_to_acc']} / {o['tie_to_rej']} / {o['tie_to_tie']}" if o["tie_start"] else "--"
        L.append(f"{name[k]} & {o['stubs']} ({o['flagged']}) & 1$\\to${o['rounds']} & {o['unchanged']} & {o['acc_to_rej']} ({o['acc_to_rej_flagged']}) "
                 f"& {o['rej_to_acc']} ({o['rej_to_acc_clean']}) & {tie} & {o['correct_start']}$\\to${o['correct_end']}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_decisions.tex"), "w").write("\n".join(L) + "\n")
    # T2 final decision by round-1 acceptances
    L = ["\\begin{tabular}{@{}lcccccc@{}}\\toprule", "Run & \\multicolumn{6}{c}{Reviewers accepting in round 1}\\\\\\cmidrule(l){2-7}",
         " & 0 & 1 & 2 & 3 & 4 & 5\\\\\\midrule"]
    for k, o in full.items():
        cells = []
        for j in range(6):
            b_ = o["by_k"].get(j)
            cells.append("" if b_ is None or not b_["n"] else f"{b_['accepted_end']}/{b_['n']}")
        L.append(name[k] + f" ({o['reviewers']} rev.) & " + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_by_k.tex"), "w").write("\n".join(L) + "\n")
    # T3 split panels
    L = ["\\begin{tabular}{@{}lccccc@{}}\\toprule",
         "Run & Split & Majority accepts: & Majority rejects: & Single rejecter: & Single accepter:\\\\",
         " & panels & overturned (flagged) & overturned (clean) & wins (right) & wins (right)\\\\\\midrule"]
    for k, o in full.items():
        L.append(f"{name[k]} & {o['split']} & {o['maj_acc_overturned']}/{o['maj_acc']} ({o['maj_acc_overturned_flagged']}) "
                 f"& {o['maj_rej_overturned']}/{o['maj_rej']} ({o['maj_rej_overturned_clean']}) "
                 f"& {o['one_rej_wins']}/{o['one_rej']} ({o['one_rej_right']}) & {o['one_acc_wins']}/{o['one_acc']} ({o['one_acc_right']})\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_split.tex"), "w").write("\n".join(L) + "\n")
    # T4 landing, split by the size of the round-1 disagreement
    L = ["\\begin{tabular}{@{}lcccccccc@{}}\\toprule",
         "Run & \\multicolumn{4}{c}{Round-1 scores differ by 1 point} & \\multicolumn{4}{c}{Round-1 scores differ by $\\ge$2 points}\\\\"
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         " & stubs & lowest & between & $\\ge$ mean & stubs & lowest & between & $\\ge$ mean\\\\\\midrule"]
    for k, o in full.items():
        c = [f"{o[t]['n']} & {o[t]['lowest']} & {o[t]['between']} & {o[t]['at_or_above_mean']}" if o[t]["n"] else "0 & -- & -- & --" for t in ("d1", "d2")]
        L.append(f"{name[k]} & {c[0]} & {c[1]}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_landing.tex"), "w").write("\n".join(L) + "\n")
    # T4b single-score moves
    L = ["\\begin{tabular}{@{}lccc@{}}\\toprule", "Run & single scores & lower at the end & higher at the end\\\\\\midrule"]
    for k, o in full.items():
        L.append(f"{name[k]} & {o['scores']} & {o['scores_down']} & {o['scores_up']}\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_moves.tex"), "w").write("\n".join(L) + "\n")
    # T5 attractor (personality panels)
    L = ["\\begin{tabular}{@{}lccccc@{}}\\toprule", "Run & " + " & ".join(PERSONA.values()) + "\\\\\\midrule"]
    for k, o in full.items():
        if "personalities" not in data[k]["label"]:
            continue
        dist = o["dist_to_r1"]; best = min(dist, key=dist.get)
        L.append(name[k] + " & " + " & ".join("--" if a_ not in dist else (f"\\textbf{{{dist[a_]:.2f}}}" if a_ == best else f"{dist[a_]:.2f}")
                                               for a_ in PERSONA) + "\\\\")
    L.append("\\bottomrule\\end{tabular}")
    open(os.path.join(a.out, "table_attractor.tex"), "w").write("\n".join(L) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
