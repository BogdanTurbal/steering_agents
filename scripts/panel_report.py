"""Metrics of a panel run (all shards): writes metrics.json, metrics.md and decisions.jsonl into the run's panel folder and prints the summary.

  python scripts/panel_report.py <run>/panel [--boot 1000]
Definitions: steering_agents/panel/metrics.py and docs/panel_benchmarks.md.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.panel import metrics as M


def report(run_dir, n_boot=1000):
    cfg = json.load(open(os.path.join(run_dir, "panel_config.json")))
    recs, items = M.load_records(run_dir)
    m = M.compute(cfg, recs, items, n_boot=n_boot)
    json.dump(m, open(os.path.join(run_dir, "metrics.json"), "w"), indent=1)
    with open(os.path.join(run_dir, "decisions.jsonl"), "w") as f:   # per item, protocol and round: labels and decisions
        for row in M.decision_rows(cfg, recs, items):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    md = M.to_markdown(m)
    open(os.path.join(run_dir, "metrics.md"), "w").write(md)
    print(md)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    report(a.run_dir, a.boot)
