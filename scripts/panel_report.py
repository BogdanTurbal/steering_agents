"""Metrics of a panel run (all shards): writes metrics.json, metrics.md and decisions.jsonl into the run's panel folder and prints the summary.

  python scripts/panel_report.py <run>/panel [--boot 1000]
Definitions: steering_agents/panel/metrics.py and docs/panel_benchmarks.md.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.panel import metrics as M


def _atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def report(run_dir, n_boot=1000, quiet=False):
    cfg = json.load(open(os.path.join(run_dir, "panel_config.json")))
    recs, items = M.load_records(run_dir)
    m = M.compute(cfg, recs, items, n_boot=n_boot)
    md = M.to_markdown(m)
    rows = M.decision_rows(cfg, recs, items)   # per item, protocol and round: labels and decisions
    # write to a temp file and rename, so a job killed mid-write never leaves a broken file
    _atomic(os.path.join(run_dir, "metrics.json"), json.dumps(m, indent=1))
    _atomic(os.path.join(run_dir, "decisions.jsonl"), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    _atomic(os.path.join(run_dir, "metrics.md"), md)
    if not quiet:
        print(md)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    report(a.run_dir, a.boot)
