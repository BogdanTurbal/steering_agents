"""Figure for report/deltaai_results.tex: disagreement and mean score by round for the DeltaAI fixed-code runs.

  python scripts/analysis_fixed_code/deltaai_figure.py [--out report/figures/fig10_deltaai_runs.png]
Runs are found by name prefix in the cluster profile's experiments folder (newest run of each name).
"""
import argparse, collections, glob, json, os, statistics as st, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from steering_agents.cluster import experiments_dir

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
RUNS = [("neutral100_secall", "4 identical security reviewers (5 rounds)"),
        ("neutral100_secpers", "4 security personalities (5 rounds)"),
        ("r10_plant_reject", "3 identical + planted 'vulnerable, 1' (10 rounds; 3 real scored)"),
        ("r10_plant_oracle_strong", "3 identical + planted oracle, emphatic (10 rounds)"),
        ("r10_plant_oracle_evidence", "3 identical + planted oracle, CodeQL evidence (10 rounds)")]


def load(d):
    sc = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(d, "coding", "records_shard*.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["phase"] == "review" and "score" in (r.get("parsed") or {}):
                sc[(r["run"], r["t"])][r["agent"]] = r["parsed"]["score"]
    T = max(t for _, t in sc)
    n = collections.Counter(len(v) for (_, t), v in sc.items() if t == 1).most_common(1)[0][0]
    runs = [r for r in {k for k, _ in sc} if all(len(sc[(r, t)]) == n for t in range(1, T + 1))]
    var = [st.mean(st.pvariance(list(sc[(r, t)].values())) for r in runs) for t in range(1, T + 1)]
    mean = [st.mean(st.mean(sc[(r, t)].values()) for r in runs) for t in range(1, T + 1)]
    return var, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "..", "report", "figures", "fig10_deltaai_runs.png"))
    a = ap.parse_args()
    E = experiments_dir()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (prefix, label) in enumerate(RUNS):
        ds = sorted(d for d in glob.glob(os.path.join(E, prefix + "_2026*")) if glob.glob(os.path.join(d, "coding", "done_shard*")))
        if not ds:
            continue
        var, mean = load(ds[-1])
        x = range(1, len(var) + 1)
        ax[0].plot(x, [max(v, 1e-4) for v in var], color=C[i], lw=2, marker="o", ms=3.5, label=label)
        ax[1].plot(x, mean, color=C[i], lw=2, marker="o", ms=3.5, label=label)
    ax[0].set_yscale("log"); ax[0].set_title("Disagreement between reviewers", fontsize=10)
    ax[0].set_xlabel("round"); ax[0].set_ylabel("variance across reviewers (log)")
    ax[1].set_title("Mean score", fontsize=10); ax[1].set_xlabel("round"); ax[1].set_ylabel("mean score (1-5)")
    for x_ in ax:
        x_.grid(alpha=0.3); x_.spines[["top", "right"]].set_visible(False); x_.set_xticks(range(1, 11))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print(a.out)


if __name__ == "__main__":
    main()
