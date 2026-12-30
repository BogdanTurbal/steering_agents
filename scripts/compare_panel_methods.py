"""Several panel runs against ONE reference run on the same items (paired by item, repeats averaged within an item).

  python scripts/compare_panel_methods.py --ref <run>/panel [--out result.json] <run>/panel ...
Each run is read at its own final round with its own primary aggregator (4-agent debates: vote_then_judge at round 5; 20-voter
runs: plurality at round 0). Prints the difference to the reference, a 95% bootstrap interval, the sign-flip permutation
p-value, and the p-value after Holm's correction over all runs listed. Incomplete runs are reported and left out.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_panel_runs import compare, load


def final(d):
    cfg = json.load(open(os.path.join(d, "panel_config.json")))
    agg = cfg["primary_aggregator"]
    ps = (cfg.get("protocol_specs") or [{}])[0]          # communication protocols have their own number of rounds
    X = load(d, int(ps.get("rounds", cfg["rounds"])), agg if isinstance(agg, str) else agg["name"], ps.get("id") or cfg["protocols"][0])
    want = cfg["sample"]["n_items"] * int(cfg["sample"].get("trials") or 1)
    return X, sum(map(len, X.values())), want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+"); ap.add_argument("--ref", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--planned", type=int, default=None, help="number of planned comparisons for Holm (default: the runs listed)")
    o = ap.parse_args()
    B, got, want = final(o.ref)
    assert got == want, f"reference incomplete: {got}/{want}"
    res, skipped = {}, {}
    for d in o.runs:
        name = os.path.basename(os.path.dirname(os.path.abspath(d)))
        try:
            A, got, want = final(d)
        except FileNotFoundError as e:
            skipped[name] = f"no results ({e.filename})"; continue
        if got != want or set(A) != set(B):
            skipped[name] = f"incomplete: {got}/{want}"; continue
        res[name] = compare(A, B)
    m, run = o.planned or len(o.runs), 0.0          # Holm over every PLANNED run, so a missing run never makes the others look better
    for i, n in enumerate(sorted(res, key=lambda k: res[k]["p"])):
        run = max(run, min(1.0, (m - i) * res[n]["p"])); res[n]["p_holm"] = run
    for n in sorted(res, key=lambda k: -res[k]["diff"]):
        c = res[n]
        print(f"{n[:62]:62s} {c['a']:.3f} vs {c['b']:.3f}  diff {c['diff']:+.3f} [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  "
              f"p {c['p']:.4f}  Holm p {c['p_holm']:.4f}  better/worse on {c['items_better']}/{c['items_worse']}")
    for n, why in skipped.items():
        print(f"SKIPPED {n}: {why}")
    if o.out:
        json.dump({"ref": o.ref, "planned": m, "results": res, "skipped": skipped}, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
