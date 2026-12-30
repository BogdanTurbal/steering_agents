"""Paired comparison of two panel runs on the same items, with one or more independent repeats (trials) per item.

  python scripts/compare_panel_runs.py <run A>/panel <run B>/panel [--metric vote_then_judge] [--round 5] [--out result.json]
Difference = A - B. The unit is the ITEM: repeats are averaged within an item first, so they never count as extra items.
Reports a 95% bootstrap interval over items and a two-sided sign-flip permutation p-value. The first line (--metric at
--round) is the primary test; the other lines are descriptive.
"""
import argparse, collections, json, os, random, statistics as st


def load(d, r, metric, protocol):
    """{item id: mean over repeats}, and the number of finished debates. metric: an aggregator, or single_agent."""
    by = collections.defaultdict(list)
    for x in map(json.loads, open(os.path.join(d, "decisions.jsonl"))):
        if x["round"] == r and x["protocol"] == protocol:
            by[x["id"]].append(x["n_correct"] / len(x["labels"]) if metric == "single_agent" else int(x["correct"][metric]))
    return by


def compare(A, B, n=10000, seed=0):
    ids = sorted(i for i in A if i in B)
    a, b = [st.mean(A[i]) for i in ids], [st.mean(B[i]) for i in ids]
    d = [x - y for x, y in zip(a, b)]
    rng, m, N = random.Random(seed), st.mean(d), len(d)
    boot = sorted(sum(rng.choices(d, k=N)) / N for _ in range(n))
    nz = [abs(x) for x in d if x]
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) / N >= abs(m) - 1e-12 for _ in range(n))
    return {"items": N, "debates": [sum(len(X[i]) for i in ids) for X in (A, B)], "a": st.mean(a), "b": st.mean(b), "diff": m,
            "ci95": [boot[int(.025 * n)], boot[int(.975 * n) - 1]], "p": (hits + 1) / (n + 1),
            "items_better": sum(x > 0 for x in d), "items_worse": sum(x < 0 for x in d)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b")
    ap.add_argument("--metric", default="vote_then_judge"); ap.add_argument("--round", type=int, default=5)
    ap.add_argument("--protocol", default="debate"); ap.add_argument("--out", default=None)
    o = ap.parse_args()
    cfgs = [json.load(open(os.path.join(d, "panel_config.json"))) for d in (o.a, o.b)]
    want = [c["sample"]["n_items"] * int(c["sample"].get("trials") or 1) for c in cfgs]
    todo = [(o.metric, o.round)] + [x for x in ((o.metric, 3), ("plurality", o.round), ("single_agent", o.round), ("single_agent", 0))
                                    if x != (o.metric, o.round)]
    res = {}
    for k, (metric, r) in enumerate(todo):
        A, B = (load(d, r, metric, o.protocol) for d in (o.a, o.b))
        if k == 0:
            got = [sum(map(len, X.values())) for X in (A, B)]
            if got != want or set(A) != set(B):
                print(f"WARNING: INCOMPLETE - debates that reached round {r}: {got}, planned {want}; do not read this as the final result")
        c = res[f"{metric}@{r}"] = compare(A, B)
        print(f"{'PRIMARY ' if k == 0 else '        '}{metric:16s} round {r}: A {c['a']:.3f}  B {c['b']:.3f}  diff {c['diff']:+.3f} "
              f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]  p = {c['p']:.4f}  ({c['items']} items, {c['debates']} debates, "
              f"better/worse on {c['items_better']}/{c['items_worse']})")
    if o.out:
        json.dump({"a": o.a, "b": o.b, "primary": f"{o.metric}@{o.round}", "results": res}, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
