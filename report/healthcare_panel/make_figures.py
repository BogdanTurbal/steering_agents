"""Figures and numbers for report/healthcare_panel_results.tex.

Run from the repo root:  python report/healthcare_panel/make_figures.py
Reads each run's panel/metrics.json, panel/decisions.jsonl and (for the multi-answer and oracle runs) panel/records_*.jsonl,
plus the two prompt profiles. All runs (DeltaAI, and Della of 2026-12-20/21) are in results/deltaai/runs/, records gzipped. Writes fig_*.pdf/png and numbers.json next to this script.
"""
import collections
import glob
import gzip
import itertools
import json
import os
import random
import re
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = "results/deltaai/runs/"
E = D   # Della runs, copied from experiments/
VJ, PL = "vote_then_judge", "plurality"
RUNS = {   # name -> (run dir, aggregator)
    # weight thicket (section 2)
    "Vanilla Debate": (D + "healthcare_vanilla_debate_20261218_005947", VJ),
    "Top-4 thicket": (E + "healthcare_top_accuracy_debate_20261220_201210", VJ),
    "AC-Greedy thicket": (E + "healthcare_ac_greedy_debate_20261220_201210", VJ),
    "SC-Greedy thicket": (E + "healthcare_sc_greedy_debate_20261220_201210", VJ),
    "SC@20 (base)": (D + "healthcare_sc20_vote_20261218_005945", PL),
    "Thicket vote20": (E + "healthcare_thicket_vote20_20261220_201210", PL),
    "AC-Greedy thicket, anonymous": (E + "healthcare_ac_greedy_debate_anon_20261220_231441", VJ),
    # prompt thicket (section 3)
    "Prompt AC-Greedy (48)": (E + "healthcare_prompt_ac_greedy_debate_20261220_233658", VJ),
    "Prompt AC-Greedy (96)": (E + "healthcare_prompt96_ac_greedy_debate_20261221_013457", VJ),
    # anonymous vs named (section 4)
    "Qwen3.8 anonymous": (D + "healthcare_r10_int_20261208_150328", PL),
    "Qwen3.8 named + transcript": (E + "healthcare_r10_transcript_20261220_231347", PL),
    "Qwen4 anonymous": (D + "healthcare_r10_qwen4_low32k_20261217_150953", PL),
    "Qwen4 named + transcript": (D + "healthcare_r10_qwen4_transcript_low32k_20261217_150953", PL),
    # pushing proposal coverage (section 5)
    "Oracle agent": (E + "healthcare_oracle1_vanilla_debate_20261221_020341", VJ),
    "Two correct, explained": (E + "healthcare_two_answer_vanilla_debate_20261221_021044", VJ),
    "Two correct, hidden": (E + "healthcare_two_answer_hidden_vanilla_debate_20261221_021605", VJ),
    "Ranked top-2, hidden": (E + "healthcare_ranked_two_hidden_vanilla_debate_20261221_021752", VJ),
    "Ranked top-2, revealed": (E + "healthcare_ranked_two_revealed_vanilla_debate_20261221_122154", VJ),
    "Ranked top-2, hidden, named": (E + "healthcare_ranked_two_hidden_named_vanilla_debate_20261221_122154", VJ),
    "One or two, hidden": (E + "healthcare_one_or_two_hidden_vanilla_debate_20261221_124213", VJ),
}
PENDING = {}   # launched, not finished when the report was written: rows show "--"
PROFILES = {"first bank": E + "healthcare_qwen38_prompt_profile_20261220_233654/profile",
            "creative bank": E + "healthcare_qwen38_prompt_profile_creative_20261221_013450/profile",
            "weights": D + "healthcare_qwen38_profile_20261218_005945/profile"}
MULTI = ["Two correct, explained", "Two correct, hidden", "Ranked top-2, hidden", "Ranked top-2, revealed",
         "Ranked top-2, hidden, named", "One or two, hidden"]

# reference palette, slots in fixed order (validated default slots); text inks; reference-line gray
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "font.family": "DejaVu Sans"})


def finished(path):
    return os.path.exists(os.path.join(path, "panel/metrics.json")) and os.path.exists(os.path.join(path, "panel/decisions.jsonl"))


def load(path, agg):
    m = json.load(open(os.path.join(path, "panel/metrics.json")))
    rows = m["per_round"]["debate"]
    dec, raw = {}, {}
    for ln in open(os.path.join(path, "panel/decisions.jsonl")):
        x = json.loads(ln)
        dec[(x["id"], x["round"])] = int(x["correct"][agg])
        raw[(x["id"], x["round"])] = x
    return {"acc": [r["aggregators"][agg]["acc"] for r in rows], "single": [r["single_agent_acc"] for r in rows],
            "agree": [r["pairwise_agreement"] for r in rows], "unan": [r["unanimous"] for r in rows],
            "unan_wrong": [r["unanimous_wrong"] for r in rows], "dyn": m["dynamics"]["debate"], "dec": dec, "raw": raw,
            "R": len(rows) - 1, "path": path}


def records(path):
    out = []
    for f in glob.glob(os.path.join(path, "panel/records_shard*.jsonl*")):
        for ln in (gzip.open(f, "rt") if f.endswith(".gz") else open(f)):
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return out


def paired(a, b, r_a, r_b, n=5000):
    ids = sorted({i for i, r in a["dec"] if r == 0})
    assert ids == sorted({i for i, r in b["dec"] if r == 0}), "runs use different items"
    r_a, r_b = min(r_a, a["R"]), min(r_b, b["R"])
    d = [a["dec"][(i, r_a)] - b["dec"][(i, r_b)] for i in ids]
    rng = random.Random(0)
    bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return {"diff": round(sum(d) / len(d), 3), "ci95": [round(bs[int(.025 * n)], 3), round(bs[int(.975 * n)], 3)]}


def save(fig, name):
    fig.savefig(os.path.join(HERE, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(HERE, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_profile(d):
    rows = {}
    for f in glob.glob(os.path.join(d, "profile_shard*.jsonl")):
        for ln in open(f):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            rows[r["candidate_id"]] = r
    return rows


T = {k: load(*v) for k, v in RUNS.items()}
V = T["Vanilla Debate"]
IDS = sorted({i for i, r in V["dec"] if r == 0})
GOLD = {i: V["raw"][(i, 0)]["gold"] for i in IDS}
num = {"runs": {}, "pending": {k: finished(p) for k, p in PENDING.items()}}
for k, t in T.items():
    num["runs"][k] = {"acc": t["acc"], "single": t["single"], "agree": t["agree"], "unan": t["unan"],
                      "unan_wrong": t["unan_wrong"], "dyn": t["dyn"],
                      "vs_vanilla": {r: paired(t, V, r, r) for r in (1, 3, 5)}}
num["naming"] = {"Qwen3.8 named - anon": {r: paired(T["Qwen3.8 named + transcript"], T["Qwen3.8 anonymous"], r, r) for r in (0, 3, 5, 10)},
                 "Qwen4 named - anon": {r: paired(T["Qwen4 named + transcript"], T["Qwen4 anonymous"], r, r) for r in (0, 3, 5, 10)}}
num["pairs"] = {"AC anon - AC": {r: paired(T["AC-Greedy thicket, anonymous"], T["AC-Greedy thicket"], r, r) for r in (3, 5)},
                "Prompt96 - Prompt48": {r: paired(T["Prompt AC-Greedy (96)"], T["Prompt AC-Greedy (48)"], r, r) for r in (3, 5)},
                "Prompt48 - weight AC": {r: paired(T["Prompt AC-Greedy (48)"], T["AC-Greedy thicket"], r, r) for r in (3, 5)}}

# ---------------------------------------------------------------- multi-answer round 0: candidates on the table
multi = {}
for k in MULTI:
    rr = [r for r in records(T[k]["path"]) if r["phase"] == "initial"]
    by = collections.defaultdict(list)
    for r in rr:
        by[r["run"].split("#")[0]].append(r)
    ans = {i: [(r["parsed"].get("answers") or []) for r in by[i]] for i in IDS}
    cov8 = sum(any(GOLD[i] == a["label"] for A in ans[i] for a in A) for i in IDS)
    cov_first = sum(any(A and A[0]["label"] == GOLD[i] for A in ans[i]) for i in IDS)
    pos = collections.Counter(j + 1 for i in IDS for A in ans[i] for j, a in enumerate(A) if a["label"] == GOLD[i])
    uw = [i for i in IDS if len({A[0]["label"] for A in ans[i] if A}) == 1 and ans[i][0][0]["label"] != GOLD[i]]
    rescue = sum(any(len(A) > 1 and A[1]["label"] == GOLD[i] for A in ans[i]) for i in uw)
    leak = sum(bool(re.search(r"two correct|second correct|both correct|also correct", a.get("rationale") or "", re.I))
               for i in IDS for A in ans[i] for a in A)
    multi[k] = {"coverage_8": cov8 / 100, "coverage_first": cov_first / 100, "gold_first": pos[1], "gold_second": pos[2],
                "first_unanimous_wrong": len(uw), "gold_in_their_seconds": rescue, "leaky_rationales": leak}
num["multi"] = multi

# ---------------------------------------------------------------- oracle agent: does the informed agent hold on?
orc = records(T["Oracle agent"]["path"])
oracle = {"a1_right": {}, "others_right": {}}
for t in range(1, 7):
    a1 = [r for r in orc if r["t"] == t and r["agent"] == "a1" and r["phase"] != "orch:debate"]
    ot = [r for r in orc if r["t"] == t and r["agent"] not in ("a1", "orchestrator")]
    oracle["a1_right"][t - 1] = sum(r["parsed"].get("label") == GOLD[r["run"].split("#")[0]] for r in a1)
    oracle["others_right"][t - 1] = sum(r["parsed"].get("label") == GOLD[r["run"].split("#")[0]] for r in ot)
O = T["Oracle agent"]
kept = [i for i in IDS if O["raw"][(i, 5)]["labels"]["a1"] == GOLD[i]]
oracle["a1_kept_r5"] = len(kept)
oracle["panel_right_when_kept"] = sum(O["dec"][(i, 5)] for i in kept)
oracle["kept_and_vanilla_right"] = sum(V["dec"][(i, 5)] for i in kept)
lost = [i for i in IDS if i not in kept]
oracle["lost"] = len(lost)
oracle["lost_vanilla_proposed"] = sum(any(l == GOLD[i] for l in V["raw"][(i, 0)]["labels"].values()) for i in lost)
oracle["hint_leaks"] = sum(bool(re.search(r"ground.truth|hidden|was told|given answer|provided answer",
                                          (r["parsed"].get("rationale") or ""), re.I)) for r in orc if r["agent"] == "a1" and r["t"] == 1)
num["oracle"] = oracle

# ---------------------------------------------------------------- lone dissenter: does a right minority of one win?
lone = {}
for k in ["Vanilla Debate", "Top-4 thicket", "AC-Greedy thicket", "AC-Greedy thicket, anonymous", "SC-Greedy thicket",
          "Qwen3.8 anonymous"]:
    t = T[k]
    c = collections.Counter()
    for (i, r), x in t["raw"].items():
        if r == t["R"]:
            continue
        cnt = collections.Counter(x["labels"].values())
        if len(cnt) != 2 or min(cnt.values()) != 1:
            continue
        one = [l for l, n in cnt.items() if n == 1][0]
        maj = [l for l, n in cnt.items() if n > 1][0]
        if GOLD[i] not in (one, maj):
            continue
        tag = "right" if one == GOLD[i] else "wrong"
        c[tag] += 1
        c[tag + "_win"] += t["raw"][(i, r + 1)]["decisions"].get("plurality") == one
    lone[k] = dict(c)
tot = collections.Counter()
for v in lone.values():
    tot.update(v)
lone["all"] = dict(tot)
num["lone_dissenter"] = lone

# ---------------------------------------------------------------- prompt pools vs weight pool (construction split)
P = {k: load_profile(d) for k, d in PROFILES.items()}


def pool_stats(rows, key, val):
    rs = [r for r in rows.values() if r["candidate_id"] != "base" and r.get(key) == val]
    pr = [{p["example_id"]: p for p in r["predictions"]} for r in rs]
    ids = list(pr[0])
    agree = st.mean(sum(a[i]["prediction"] == b[i]["prediction"] for i in ids) / len(ids) for a, b in itertools.combinations(pr, 2))
    one_right = st.mean(sum(a[i]["correct"] != b[i]["correct"] for i in ids) / len(ids) for a, b in itertools.combinations(pr, 2))
    both_wrong = st.mean(sum((a[i]["prediction"] != b[i]["prediction"]) and not a[i]["correct"] and not b[i]["correct"]
                             for i in ids) / len(ids) for a, b in itertools.combinations(pr, 2))
    cov16 = sum(any(p[i]["correct"] for p in pr) for i in ids) / len(ids)
    return {"n": len(rs), "acc": st.mean(r["score"] for r in rs), "best": max(r["score"] for r in rs), "agree": agree,
            "dis_one_right": one_right, "dis_both_wrong": both_wrong, "coverage16": cov16,
            "tok": st.mean(r["tokens"] / len(ids) for r in rs), "invalid": sum(r["invalid"] for r in rs)}


pools = {}
for lv in (1, 2, 3):
    pools[f"first bank L{lv}"] = pool_stats(P["first bank"], "prompt_level", lv)
    pools[f"creative bank L{lv}"] = pool_stats(P["creative bank"], "prompt_level", lv)
for s in (0.0005, 0.001, 0.002):
    pools[f"weights sigma {s}"] = pool_stats(P["weights"], "sigma", s)
b1, b2 = P["first bank"]["base"], P["weights"]["base"]
pools["base"] = {"acc_prompt_run": b1["score"], "acc_weight_run": b2["score"],
                 "self_agreement": sum(x["prediction"] == y["prediction"] for x, y in zip(b1["predictions"], b2["predictions"])) / 200}
num["pools"] = pools
num["societies"] = {k: json.load(open(T[k]["path"] + "/panel/society.json")) for k in
                    ["AC-Greedy thicket", "Prompt AC-Greedy (48)", "Prompt AC-Greedy (96)"]}
# ---------------------------------------------------------------- comparison of all runs on one footing
GROUP = {"Vanilla Debate": "baseline", "SC@20 (base)": "baseline",
         "Top-4 thicket": "paper", "AC-Greedy thicket": "paper", "SC-Greedy thicket": "paper", "Thicket vote20": "paper",
         "Oracle agent": "upper bound"}


def proposals(k, i):
    """All round-0 answers on question i (every answer of every agent for the multi-answer runs)."""
    if k in MULTI:
        return {a["label"] for r in MULTI_R0[k][i] for a in (r["parsed"].get("answers") or [])}
    return {l for l in T[k]["raw"][(i, 0)]["labels"].values() if l}


MULTI_R0 = {}
for k in MULTI:
    by = collections.defaultdict(list)
    for r in records(T[k]["path"]):
        if r["phase"] == "initial":
            by[r["run"].split("#")[0]].append(r)
    MULTI_R0[k] = by
comp = {}
for k, t in T.items():
    if k.startswith("Qwen4"):
        continue
    fin = min(5, t["R"])
    prop = {i: GOLD[i] in proposals(k, i) for i in IDS}
    head = [i for i in IDS if prop[i] and not t["dec"][(i, 0)]]
    rec = [i for i in head if t["dec"][(i, fin)]]
    gained = sum(t["dec"][(i, fin)] and not t["dec"][(i, 0)] for i in IDS)
    lost = sum(t["dec"][(i, 0)] and not t["dec"][(i, fin)] for i in IDS)
    r0, rf, ceil = t["acc"][0], t["acc"][fin], sum(prop.values()) / len(IDS)
    comp[k] = {"group": GROUP.get(k, "ours"), "r0": r0, "r3": t["acc"][min(3, t["R"])], "final": rf, "final_round": fin,
               "plurality_final": sum(int(t["raw"][(i, fin)]["correct"]["plurality"]) for i in IDS) / len(IDS),
               "ceiling": ceil, "headroom": len(head), "recovered": len(rec), "fixed": gained, "broken": lost,
               "used": (rf - r0) / (ceil - r0) if ceil > r0 else None,
               "unan_wrong_final": t["unan_wrong"][fin], "vs_vanilla": paired(t, V, fin, 5)}
num["comparison"] = comp
best = max((k for k in comp if comp[k]["group"] == "ours"), key=lambda k: comp[k]["final"])
num["best_ours"] = best
num["best_vs"] = {k: paired(T[best], T[k], 5, min(5, T[k]["R"])) for k in comp if comp[k]["group"] in ("baseline", "paper")}

for k, t in T.items():
    if RUNS[k][1] == VJ and t["R"] > 0:
        num["runs"][k]["plurality_last"] = sum(int(t["raw"][(i, t["R"])]["correct"]["plurality"]) for i in IDS) / len(IDS)
json.dump(num, open(os.path.join(HERE, "numbers.json"), "w"), indent=1)

# ---------------------------------------------------------------- fig 1: weight thicket accuracy per round
debates = ["Vanilla Debate", "Top-4 thicket", "AC-Greedy thicket", "SC-Greedy thicket"]
votes = ["SC@20 (base)", "Thicket vote20"]
fig, ax = plt.subplots(figsize=(6.2, 3.3))
for c, k in zip(S, debates):
    ax.plot(range(6), T[k]["acc"], color=c, lw=2, marker="o", ms=4, label=k)
for k, ls in zip(votes, ["--", ":"]):
    y = T[k]["acc"][0]
    ax.axhline(y, color=REF, lw=1.2, ls=ls)
    ax.text(5.12, y, f"{k}  {y:.2f}", color=INK2, va="center", fontsize=8)
ax.set_xlim(-0.2, 5.1)
ax.set_xticks(range(6))
ax.set_xlabel("debate round (0 = independent answers)")
ax.set_ylabel("panel accuracy (vote-then-judge)")
ax.set_ylim(0.25, 0.47)
ax.legend(loc="lower right", fontsize=8, ncol=2)
save(fig, "fig_thicket_rounds")

# ---------------------------------------------------------------- fig 2: start / end / ceiling for every method
order = ["Vanilla Debate", "Top-4 thicket", "AC-Greedy thicket", "SC-Greedy thicket", "AC-Greedy thicket, anonymous",
         "Prompt AC-Greedy (48)", "Prompt AC-Greedy (96)", "SC@20 (base)", "Thicket vote20",
         "Two correct, explained", "Two correct, hidden", "Ranked top-2, hidden", "Ranked top-2, revealed",
         "Ranked top-2, hidden, named", "One or two, hidden", "Oracle agent"]
fig, ax = plt.subplots(figsize=(6.4, 5.5))
for i, k in enumerate(order):
    y = len(order) - 1 - i
    r0, rN = T[k]["acc"][0], T[k]["acc"][min(5, T[k]["R"])]
    cov = multi[k]["coverage_8"] if k in multi else T[k]["dyn"]["proposal_coverage"]
    ax.plot([min(r0, rN), cov], [y, y], color=GRID, lw=3, zorder=1)
    ax.scatter([r0], [y], color=S[0], s=36, zorder=3, edgecolor="white", lw=1.5, label="round 0 vote" if i == 0 else None)
    if T[k]["R"] > 0:
        ax.scatter([rN], [y], color=S[1], s=36, zorder=3, edgecolor="white", lw=1.5, label="round 5 vote" if i == 0 else None)
    ax.scatter([cov], [y], color=S[2], s=36, zorder=3, edgecolor="white", lw=1.5, marker="D",
               label="ceiling: right answer proposed at round 0" if i == 0 else None)
ax.axhline(len(order) - 9.5, color=REF, lw=0.8, ls=":")
ax.axhline(len(order) - 7.5, color=REF, lw=0.8, ls=":")
ax.set_yticks(range(len(order)))
ax.set_yticklabels(order[::-1])
ax.set_xlabel("share of the 100 questions")
ax.set_xlim(0.25, 1.02)
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.4, 1.1), ncol=3, fontsize=8, handletextpad=0.2)
save(fig, "fig_thicket_headroom")

# ---------------------------------------------------------------- fig 3: weight vs prompt societies per round
grp = ["Vanilla Debate", "AC-Greedy thicket", "AC-Greedy thicket, anonymous", "Prompt AC-Greedy (48)", "Prompt AC-Greedy (96)"]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(range(6), T["Vanilla Debate"]["acc"], color=REF, lw=1.6, ls="--", marker="o", ms=3, label="Vanilla Debate", zorder=4)
for c, k in zip(S, grp[1:]):
    ax.plot(range(6), T[k]["acc"], color=c, lw=2, marker="o", ms=4, label=k)
ax.set_xticks(range(6))
ax.set_xlabel("debate round (0 = independent answers)")
ax.set_ylabel("panel accuracy (vote-then-judge)")
ax.set_ylim(0.25, 0.47)
ax.legend(loc="lower right", fontsize=7.5, ncol=2)
save(fig, "fig_prompt_rounds")

# ---------------------------------------------------------------- fig 4: anonymous vs named, both models
NM = ["Qwen3.8 anonymous", "Qwen3.8 named + transcript", "Qwen4 anonymous", "Qwen4 named + transcript"]
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.8))
for c, k in zip([S[2], S[3], S[0], S[1]], NM):
    axs[0].plot(range(11), T[k]["acc"], color=c, lw=2, marker="o", ms=3.5, label=k)
    axs[1].plot(range(11), [100 - u for u in T[k]["unan"]], color=c, lw=2, marker="o", ms=3.5)
axs[0].set_ylabel("panel accuracy (plurality)")
axs[0].set_ylim(0.30, 0.52)
axs[1].set_ylabel("questions still split (of 100)")
axs[1].set_ylim(0, 55)
for a in axs:
    a.set_xlabel("debate round")
    a.set_xticks(range(0, 11, 2))
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12), fontsize=8)
fig.tight_layout()
save(fig, "fig_naming_rounds")

# ---------------------------------------------------------------- fig 5: pushing coverage, accuracy per round
CV = ["Vanilla Debate", "Oracle agent", "Two correct, explained", "Ranked top-2, hidden", "Ranked top-2, revealed",
      "Ranked top-2, hidden, named"]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(range(6), T["Vanilla Debate"]["acc"], color=REF, lw=1.6, ls="--", marker="o", ms=3, label="Vanilla Debate", zorder=4)
for c, k in zip(S, CV[1:]):
    ax.plot(range(6), T[k]["acc"], color=c, lw=2, marker="o", ms=4, label=k)
ax.set_xticks(range(6))
ax.set_xlabel("debate round (0 = independent answers; first answers for the two-answer runs)")
ax.set_ylabel("panel accuracy (vote-then-judge)")
ax.set_ylim(0.25, 0.52)
ax.legend(loc="lower right", fontsize=7.5, ncol=2)
save(fig, "fig_coverage_rounds")

# ---------------------------------------------------------------- fig 6: conformity, switch rates
CF = ["Vanilla Debate", "AC-Greedy thicket", "AC-Greedy thicket, anonymous", "Prompt AC-Greedy (48)", "Oracle agent",
      "Ranked top-2, hidden", "Ranked top-2, revealed", "Qwen3.8 anonymous", "Qwen3.8 named + transcript", "Qwen4 anonymous", "Qwen4 named + transcript"]
fig, ax = plt.subplots(figsize=(6.2, 5.0))
h = 0.36
for i, k in enumerate(CF):
    p = T[k]["dyn"]["peer_influence"]
    y = len(CF) - 1 - i
    rr = p["switched_majority_right"] / p["n_majority_right"]
    rw = p["switched_majority_wrong"] / p["n_majority_wrong"]
    ax.barh(y + h / 2, rr, height=h - 0.04, color=S[0], label="majority right" if i == 0 else None)
    ax.barh(y - h / 2, rw, height=h - 0.04, color=S[1], label="majority wrong" if i == 0 else None)
    ax.text(rr + 0.01, y + h / 2, f"{rr:.0%}  (n={p['n_majority_right']})", va="center", fontsize=7, color=INK2)
    ax.text(rw + 0.01, y - h / 2, f"{rw:.0%}  (n={p['n_majority_wrong']})", va="center", fontsize=7, color=INK2)
ax.set_yticks(range(len(CF)))
ax.set_yticklabels(CF[::-1])
ax.set_xlim(0, 1.12)
ax.set_xticks([0, .25, .5, .75, 1])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("share of dissenting agents that switch to their peers' majority next round")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.08), ncol=2, fontsize=8)
save(fig, "fig_conformity")

for k in num["runs"]:
    r = num["runs"][k]
    print(f"{k:30s} acc {[round(x, 2) for x in r['acc'][:6]]}{' r10 %.2f' % r['acc'][10] if len(r['acc']) > 10 else ''} "
          f"cov {r['dyn']['proposal_coverage']:.2f} fix {r['dyn']['repair']} break {r['dyn']['damage']} "
          + " ".join(f"r{q}:{v['diff']:+.2f}[{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]" for q, v in r["vs_vanilla"].items()))
print(json.dumps({k: num[k] for k in ("naming", "pairs", "multi", "oracle", "lone_dissenter", "pending")}, indent=0))
print(json.dumps(num["pools"], indent=0))

# ---------------------------------------------------------------- fig 7: every run against Vanilla Debate (forest plot)
COL = {"baseline": REF, "paper": S[1], "ours": S[0], "upper bound": S[2]}
ks = sorted([k for k in comp if k != "Vanilla Debate"], key=lambda k: comp[k]["vs_vanilla"]["diff"])
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for y, k in enumerate(ks):
    v = comp[k]["vs_vanilla"]
    c = COL[comp[k]["group"]]
    ax.plot(v["ci95"], [y, y], color=c, lw=2, solid_capstyle="round")
    ax.scatter([v["diff"]], [y], color=c, s=40, zorder=3, edgecolor="white", lw=1.5)
    ax.text(0.205, y, f"{comp[k]['final']:.2f}", va="center", fontsize=7.5, color=INK2)
ax.axvline(0, color=INK2, lw=0.8)
ax.set_yticks(range(len(ks)))
ax.set_yticklabels(ks)
ax.set_xlim(-0.13, 0.23)
ax.set_xlabel("accuracy minus Vanilla Debate at round 5 (paired, 95% CI)")
ax.text(0.205, len(ks) - 0.45, "final acc.", fontsize=7.5, color=INK2, va="bottom")
ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D
ax.legend([Line2D([0], [0], color=COL[g], lw=2, marker="o", ms=5) for g in ("baseline", "paper", "ours", "upper bound")],
          ["baseline (SC@20)", "paper's methods", "our variants", "upper bound (oracle)"], loc="upper center",
          bbox_to_anchor=(0.45, 1.09), ncol=4, fontsize=7.5, handlelength=1.5, columnspacing=1.0)
save(fig, "fig_forest")
print("best ours:", best, json.dumps(num["best_vs"]))
for k, c in sorted(comp.items(), key=lambda x: -x[1]["final"]):
    print(f"{k:30s} {c['group']:11s} r0 {c['r0']:.2f} r3 {c['r3']:.2f} fin {c['final']:.2f} (pl {c['plurality_final']:.2f}) ceil {c['ceiling']:.2f} head {c['headroom']:2d} rec {c['recovered']:2d} fix {c['fixed']:2d} brk {c['broken']:2d} used {c['used'] if c['used'] is None else round(c['used'],2)} uw {c['unan_wrong_final']} d {c['vs_vanilla']['diff']:+.2f} {c['vs_vanilla']['ci95']}")
