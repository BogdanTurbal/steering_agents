"""Tables, figures and numbers for the follow-up sections (200 new questions x 2) of report/healthcare_panel_results.tex.

Run from the repo root:  python report/healthcare_panel/make_followup.py [--protocol-runs DIR]
Reads panel/{metrics.json,decisions.jsonl,records_*} of the 200x2 runs in experiments/ and of the communication-protocol runs
(another worktree by default). Writes followup_numbers.json, followup_tables.tex and fig_followup_*.pdf/png next to this script.
"""
import argparse, collections, glob, json, os, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_UP

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
from compare_panel_runs import compare

ap = argparse.ArgumentParser()
ap.add_argument("--protocol-runs", default="../steering_agents_protocols/experiments")
PR = ap.parse_args().protocol_runs
one = lambda pat: (lambda g: g[0] if len(g) == 1 else sys.exit(f"{pat}: {g}"))(glob.glob(pat))
T = lambda n: one(f"experiments/healthcare_{n}_200x2_2026*")
C = lambda n: one(f"experiments/healthcare_{n}_confirm200x2_2026*")

ROUND0 = [("If I'm wrong", "r0_if_wrong"), ("Two correct, each option once", "r0_two_correct_distinct"),
          ("Trap warning for half", "r0_trap_half"), ("Two correct, then a duel", "r0_two_correct_duel"),
          ("Two answers with probabilities", "r0_two_probabilities"), ("Two correct, for and against", "r0_two_correct_pro_con"),
          ("Evidence only", "r0_evidence_only"), ("Options split in halves", "r0_split_halves"),
          ("Three correct, explained", "r0_three_correct"), ("Two correct, candidates kept", "r0_two_correct_keep_pool"),
          ("Eliminate to two", "r0_eliminate_to_two"), ("Options split in quarters", "r0_split_quarters")]
CONF = [("Two correct, explained", "two_answer_vanilla_debate"), ("Ranked top-2, revealed", "ranked_two_revealed_vanilla_debate"),
        ("One or two, hidden", "one_or_two_hidden_vanilla_debate"), ("Prompt AC-Greedy, 48 prompts", "prompt_ac_greedy_debate"),
        ("Ranked top-2, hidden", "ranked_two_hidden_vanilla_debate"), ("AC-Greedy thicket", "ac_greedy_debate"),
        ("SC@20 (no debate)", "sc20_vote")]
PROT = [("Blind lab", "blind_lab"), ("Courtroom", "courtroom"), ("Evidence board", "evidence_board"),
        ("Independent audit", "independent_audit"), ("M\\&M conference", "mm_conference"), ("Corridor consults", "corridor_consults"),
        ("Sealed appeals", "sealed_appeals"), ("Pairwise tournament", "pairwise_tournament"), ("Ranked ballot", "ranked_ballot"),
        ("Dissent hearing", "dissent_hearing")]


class Run:
    def __init__(s, d):
        s.dir, s.m = d, json.load(open(d + "/panel/metrics.json"))
        s.R, s.agg = s.m["rounds"], s.m["primary_aggregator"]
        s.dec = collections.defaultdict(dict)
        for x in map(json.loads, open(d + "/panel/decisions.jsonl")):
            s.dec[x["run"]][x["round"]] = x
        s.first, s.every = s.initial()
        assert len(s.dec) == 400 and all(s.R in v for v in s.dec.values()), d
    def ok(s, k, r=None): return int(s.dec[k][s.R if r is None else r]["correct"][s.agg])
    def acc(s, r=None): return st.mean(s.ok(k, r) for k in s.dec)
    def by(s, r=None):
        o = collections.defaultdict(list)
        for k in s.dec: o[k.split("#")[0]].append(s.ok(k, r))
        return o
    def trials(s):
        o = collections.defaultdict(list)
        for k in s.dec: o[k.split("#")[1]].append(s.ok(k))
        return [st.mean(o[t]) for t in sorted(o)]
    def initial(s):
        first, every = collections.defaultdict(set), collections.defaultdict(set)
        for f in glob.glob(s.dir + "/panel/records_*.jsonl"):
            for x in map(json.loads, open(f)):
                if x["phase"] == "initial" and x.get("parsed"):
                    p = x["parsed"]; first[x["run"]].add(p["label"])
                    every[x["run"]] |= {p["label"]} | {a["label"] for a in p.get("answers") or []}
        return first, every
    def ceiling(s):
        return st.mean(v[0]["gold"] in s.every[k] for k, v in s.dec.items())


def pool(*rs):
    o = collections.defaultdict(list)
    for r in rs:
        for i, v in r.by().items(): o[i] += v
    return o


N = {}
paths = {"V": C("vanilla_debate"), "V2": one("experiments/healthcare_vanilla_debate_confirm_repeat2_200x2_2026*"),
         "W": T("r0_if_wrong"), "W2": one("experiments/healthcare_r0_if_wrong_repeat2_200x2_2026*")}
paths.update({("r0", n): T(k) for n, k in ROUND0}); paths.update({("c", n): C(k) for n, k in CONF})
paths.update({(o, n): one(f"{PR}/healthcare_{o}_{k}_200x2_2026*") for o in ("vanilla", "if_wrong") for n, k in PROT})
ex = ProcessPoolExecutor(8)
A = dict(zip(paths, ex.map(Run, paths.values())))
V, V2, W, W2 = (A[k] for k in ("V", "V2", "W", "W2"))
V4, W4 = pool(V, V2), pool(W, W2)
N["repeats"] = {"vanilla": V.trials() + V2.trials(), "if_wrong": W.trials() + W2.trials(),
                "first": compare(W.by(), V.by()), "new": compare(W2.by(), V2.by()), "all": compare(W4, V4),
                "rounds_vanilla": [(V.acc(r) + V2.acc(r)) / 2 for r in range(6)], "rounds_if_wrong": [(W.acc(r) + W2.acc(r)) / 2 for r in range(6)],
                "ceil": {n: r.ceiling() for n, r in (("v", V), ("v2", V2), ("w", W), ("w2", W2))}}


def row(r, ref, ref4):
    fixed = sum(r.ok(k) > r.ok(k, 0) for k in r.dec); broken = sum(r.ok(k) < r.ok(k, 0) for k in r.dec)
    return {"dir": os.path.basename(r.dir), "r0": r.acc(0), "r3": r.acc(3) if r.R == 5 and "debate" in r.m["protocols"] else None, "final": r.acc(),
            "trials": r.trials(), "ceiling": r.ceiling(), "fixed": fixed, "broken": broken,
            "vs": compare(r.by(), ref.by()), "vs4": compare(r.by(), ref4),
            "tokens": sum(v["gen_tokens"] for k, v in r.m["cost"].items() if k != "initial") / 400,
            "calls": sum(v["calls"] for k, v in r.m["cost"].items() if k != "initial") / 400,
            "failed": {k: [v["failed"], v["calls"]] for k, v in r.m["cost"].items() if v["failed"]}}


jobs = {("vanilla",): (V, V, V4), ("if_wrong_debate",): (W, W, W4)}
jobs.update({("round0", n): (A["r0", n], V, V4) for n, _ in ROUND0}); jobs.update({("confirm", n): (A["c", n], V, V4) for n, _ in CONF})
for o, ref, ref4 in (("vanilla", V, V4), ("if_wrong", W, W4)):
    for n, _ in PROT:
        r = A[o, n]
        assert all(r.dec[x][0]["labels"] == ref.dec[x][0]["labels"] for x in ref.dec), (o, n)   # same round 0
        jobs["protocols", o, n] = (r, ref, ref4)
ex = ProcessPoolExecutor(8)   # new workers: the first ones started before row() existed
for k, x in zip(jobs, ex.map(row, *zip(*jobs.values()))):
    d = N
    for q in k[:-1]: d = d.setdefault(q, {})
    d[k[-1]] = x

# where the right answer is after round 0, and what each protocol does with it
N["where"] = {}
for o, ref in (("vanilla", V), ("if_wrong", W)):
    first, every = ref.first, ref.every; g = {k: v[0]["gold"] for k, v in ref.dec.items()}
    lead = {k for k in g if ref.ok(k, 0)}
    G = {"leads": lead, "first, not leading": {k for k in g if g[k] in first[k]} - lead,
         "backup only": {k for k in g if g[k] in every[k] - first[k]}, "nowhere": {k for k in g if g[k] not in every[k]}}
    assert sum(map(len, G.values())) == 400
    N["where"][o] = {"n": {a: len(b) for a, b in G.items()},
                     "right": {n: {a: sum(r.ok(k) for k in b) for a, b in G.items()} for n, r in [("Plain debate", ref)] + [(n, A[o, n]) for n, _ in PROT]}}
json.dump(N, open(HERE + "/followup_numbers.json", "w"), indent=1)

# ---------------------------------------------------------------- tables
def h(x, p="+"):   # 3 decimals, halves rounded away from zero (0.4125 -> 0.413)
    x = Decimal(repr(round(x, 6))).quantize(Decimal("0.001"), ROUND_HALF_UP); return f"{x:{p}}"
f3 = lambda x: "---" if x is None else h(x, "")
sg = lambda x: "$\\phantom{+}0.000$" if abs(x) < 5e-4 else f"${h(x)}$"
ci = lambda c: f"{sg(c['diff'])} [${h(c['ci95'][0])},{h(c['ci95'][1])}$]"
bw = lambda c: f"{c['items_better']} / {c['items_worse']}"
tr = lambda t: " / ".join(f"{x:.3f}" for x in t)   # one repeat = 200 questions, exact at 3 decimals
order = lambda d: sorted(d, key=lambda n: -d[n]["final"])
out = []
def table(name, rows): out.append(f"%% {name}\n" + "\n".join(r + " \\\\" for r in rows))
v = N["vanilla"]
core = lambda x, d: f"{f3(x['r0'])} & {f3(x['r3'])} & {f3(x['final'])} & {tr(x['trials'])} & {d} & {x['ceiling']:.2f} & {x['fixed']} / {x['broken']}"
vs = lambda x: f"{ci(x['vs'])} & {bw(x['vs'])}"
table("round0", ["Vanilla Debate & " + core(v, "--- & ---")] + [f"{n} & " + core(x, vs(x)) for n in order(N["round0"]) for x in [N["round0"][n]]])
OLDN = {"SC@20 (no debate)": "SC@20 (base)", "Prompt AC-Greedy, 48 prompts": "Prompt AC-Greedy (48)"}
OLD = json.load(open(HERE + "/numbers.json"))["comparison"]
def old(n):
    x = OLD[OLDN.get(n, n)]; c = x.get("vs_vanilla")
    return f"{x['final']:.2f} & " + (f"${c['diff']:+.2f}$ [${c['ci95'][0]:+.2f},{c['ci95'][1]:+.2f}$]" if c and n != "Vanilla Debate" else "---")
table("confirm", [f"Vanilla Debate & {old('Vanilla Debate')} & {f3(v['final'])} & {tr(v['trials'])} & --- & --- & {v['ceiling']:.2f}"] +
      [f"{n} & {old(n)} & {f3(x['final'])} & {tr(x['trials'])} & {vs(x)} & {x['ceiling']:.2f}" for n in order(N["confirm"]) for x in [N["confirm"][n]]])
R = N["repeats"]
table("repeats", [f"{t} & {f3(R[k]['a'])} & {f3(R[k]['b'])} & {ci(R[k])} & {bw(R[k])}" for t, k in (("Repeats 1--2", "first"), ("Repeats 3--4", "new"), ("All four", "all"))])
for o in ("vanilla", "if_wrong"):
    x = N["vanilla"] if o == "vanilla" else N["if_wrong_debate"]
    table("protocols " + o, [f"Plain debate & {f3(x['final'])} & {tr(x['trials'])} & --- & --- & --- & {x['calls']:.0f} & {x['tokens']/1000:.1f}k"] +
          [f"{n} & {f3(p['final'])} & {tr(p['trials'])} & {ci(p['vs'])} & {bw(p['vs'])} & {ci(p['vs4'])} & {p['calls']:.0f} & {p['tokens']/1000:.1f}k" for n in order(N["protocols"][o]) for p in [N["protocols"][o][n]]])
    w = N["where"][o]; cols = list(w["n"])
    table("where " + o, ["Debates & " + " & ".join(str(w["n"][c]) for c in cols) + " & 400"] + [f"{n} & " + " & ".join(str(w["right"][n][c]) for c in cols) + f" & {sum(w['right'][n].values())}" for n in sorted(w["right"], key=lambda n: -sum(w["right"][n].values()))])
open(HERE + "/followup_tables.tex", "w").write("\n\n".join(out) + "\n")

# ---------------------------------------------------------------- figures (same look as make_figures.py)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
S = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "font.family": "DejaVu Sans"})
def save(fig, name):
    fig.tight_layout()
    for e in ("pdf", "png"): fig.savefig(f"{HERE}/{name}.{e}", dpi=200, bbox_inches="tight")
    plt.close(fig)
def forest(ax, items, col):
    for y, (n, x) in enumerate(items):
        c = x["vs"]; k = col(n)
        ax.plot(c["ci95"], [y, y], color=k, lw=2, solid_capstyle="round")
        ax.scatter([c["diff"]], [y], color=k, s=40, zorder=3, edgecolor="white", lw=1.5)
        ax.text(1.02, y, f"{h(x['final'], '')}", va="center", fontsize=7.5, color=INK2, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=INK2, lw=0.8); ax.set_yticks(range(len(items))); ax.set_yticklabels([n.replace("\\&", "&") for n, _ in items])
    ax.text(1.02, len(items) - 0.35, "accuracy", fontsize=7.5, color=INK2, va="bottom", transform=ax.get_yaxis_transform())
    ax.set_ylim(-0.6, len(items) - 0.4); ax.grid(axis="y", visible=False)

every = sorted({**N["round0"], **N["confirm"]}.items(), key=lambda t: t[1]["vs"]["diff"])
fig, ax = plt.subplots(figsize=(6.6, 5.6))
forest(ax, every, lambda n: S[0] if n in N["round0"] else S[1])
ax.set_xlabel("accuracy minus Vanilla Debate (paired over 200 questions, 95% CI)")
ax.legend([Line2D([0], [0], color=c, lw=2, marker="o", ms=5) for c in S[:2]], ["new round-0 variants", "methods from the 100-question study"], loc="upper center", bbox_to_anchor=(0.4, 1.1), ncol=2, fontsize=8)
save(fig, "fig_followup_round0")

names = sorted((n for n, _ in PROT), key=lambda n: N["protocols"]["vanilla"][n]["final"] + N["protocols"]["if_wrong"][n]["final"])
fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.9), sharex=True)
for ax, o, t in zip(axs, ("vanilla", "if_wrong"), ("One-answer opening", "\"If I'm wrong\" opening")):
    forest(ax, [(n, N["protocols"][o][n]) for n in names], lambda n: S[0]); ax.set_title(t, fontsize=9, pad=14)
    ax.set_xlabel("minus plain debate, same opening", fontsize=8.5)
axs[1].set_yticklabels([]); fig.subplots_adjust(wspace=0.3)
save(fig, "fig_followup_protocols")
