"""Debate dynamics of panel runs, from decisions.jsonl (written by scripts/panel_report.py): how often agents change their
answer depending on how many peers agree with them and whether they were right, which way the changes go, and how often a
correct minority is talked out of it. Compare runs side by side (e.g. bare vs GEPA-tuned prompts).

  python scripts/panel_dynamics.py <run>/panel [<run2>/panel ...] [--protocol debate] [--out dynamics.md]
"""
import argparse, json, os, sys
from collections import Counter, defaultdict


def load(run_dir, protocol):
    rows = [json.loads(l) for l in open(os.path.join(run_dir, "decisions.jsonl"))]
    cfg = json.load(open(os.path.join(run_dir, "panel_config.json")))
    by = defaultdict(dict)
    for r in rows:
        if r.get("protocol", protocol) == protocol:
            by[r["run"]][r["round"]] = r
    return cfg, by


def dynamics(cfg, by):
    pos = cfg["benchmark_spec"].get("positive")
    lone = {True: [0, 0], False: [0, 0]}     # lone dissenter right / wrong: [n, switched]
    maj = {True: [0, 0], False: [0, 0]}      # agent with >= 3 of 4 peers agreeing (5 agents) or the analogous majority
    direction = Counter()
    flips = Counter()                        # panel decision right/wrong at round 0 vs last round
    crushed = 0                              # items: 1-2 correct agents at round 0, 0 at the last round
    n_items, invalid = 0, 0
    for run, rs in by.items():
        if 0 not in rs:
            continue
        R = max(rs)
        if R == 0:
            continue
        n_items += 1
        gold = rs[0]["gold"]
        agg = cfg.get("primary_aggregator") or ("majority" if pos else "plurality")
        if agg not in rs[0]["correct"]:
            agg = next(iter(rs[0]["correct"]))
        flips[("R" if rs[0]["correct"][agg] else "W") + "->" + ("R" if rs[R]["correct"][agg] else "W")] += 1
        if 0 < rs[0]["n_correct"] <= 2 and rs[R].get("n_valid", 0) > 0 and rs[R]["n_correct"] == 0:
            crushed += 1
        v_rounds = sorted(r for r, row in rs.items() if row.get("n_valid", 0) > 0)
        for t0, t1 in zip(v_rounds, v_rounds[1:]):
            L, N = rs[t0]["labels"], rs[t1]["labels"]
            n = len(L)
            for a, lab in L.items():
                if lab is None:
                    continue
                if N.get(a) is None:   # invalid answer in the next round: not a switch, counted apart
                    invalid += 1
                    continue
                agree = sum(1 for b, m in L.items() if b != a and m == lab)
                right = lab == gold
                moved = N.get(a) != lab
                if agree == 0 and n > 2:
                    lone[right][0] += 1; lone[right][1] += moved
                if agree >= (n - 1) * 3 / 4:
                    maj[right][0] += 1; maj[right][1] += moved
                if moved and pos:
                    direction["to " + ("positive" if N.get(a) == pos else "negative")] += 1
                elif moved:
                    direction["to " + ("right" if N.get(a) == gold else "wrong")] += 1
    pct = lambda x: f"{x[1]}/{x[0]} ({100 * x[1] / x[0]:.0f}%)" if x[0] else "0/0"
    return {"items": n_items, "panel R->W": flips["R->W"], "panel W->R": flips["W->R"], "correct minority silenced": crushed,
            "lone dissenter switches, when right": pct(lone[True]), "lone dissenter switches, when wrong": pct(lone[False]),
            "majority agent switches, when right": pct(maj[True]), "majority agent switches, when wrong": pct(maj[False]),
            "switch direction": dict(direction), "valid -> invalid answers (not counted)": invalid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--protocol", default="debate")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    for d in a.runs:
        cfg, by = load(d, a.protocol)
        res[d] = dynamics(cfg, by)
    keys = list(next(iter(res.values())))
    md = ["| measure | " + " | ".join(os.path.basename(os.path.dirname(os.path.abspath(d))) or d for d in res) + " |",
          "|---|" + "---|" * len(res)]
    md += [f"| {k} | " + " | ".join(str(v[k]) for v in res.values()) + " |" for k in keys]
    text = "\n".join(md)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
