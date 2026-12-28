"""Choosing a society of K neural-thicket agents from a profiled pool (Zhao et al. 2026, Sec. 4 and their selection.py).

Profile rows (scripts/thicket_profile.py, one per candidate):
  {"candidate_id", "seed", "sigma", "score", "predictions": [{"example_id", "prediction", "correct"}, ...]}
score = accuracy on the construction split (never the test items).

Methods (same rules as the paper's code):
  top_accuracy  the K candidates with the highest construction accuracy (the "Top-K" / "Neural Thicket" baseline)
  ac_greedy     answer-coverage greedy (labels): add the candidate that most increases the share of construction questions
                answered correctly by SOME member; ties -> higher accuracy, then candidate id
  sc_greedy     support-coverage greedy (label-free): a candidate's score on a question is the share of the pool giving the
                same answer; maximise the mean over questions of the best member's score; ties -> seeded random choice
  random        K candidates drawn with the seed (a control)
"""
import glob
import json
import os
import random
from collections import Counter


def profile_files(path):
    if isinstance(path, (list, tuple)):   # several profiles of one pool (same construction items), e.g. two prompt banks
        return [f for x in path for f in profile_files(x)]
    return [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "**", "profile*.jsonl"), recursive=True))


def load_profiles(path, include_base=False):
    """All complete candidate rows under `path` (a .jsonl or a directory of profile shards); duplicates: last row wins."""
    rows = {}
    for f in profile_files(path):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["candidate_id"]] = r
    if not include_base:
        rows = {k: v for k, v in rows.items() if not v.get("is_base", float(v["sigma"]) == 0)}   # prompt candidates: sigma 0, not base
    if not rows:
        raise ValueError(f"no candidate profiles under {path}")
    ids = None
    for r in rows.values():
        cur = tuple(sorted(str(p["example_id"]) for p in r["predictions"]))
        if ids is None:
            ids = cur
        elif cur != ids:
            raise ValueError(f"candidate {r['candidate_id']} covers different construction items")
    return list(rows.values())


def _pred(r):
    return {str(p["example_id"]): p.get("prediction") for p in r["predictions"]}


def _corr(r):
    return {str(p["example_id"]): bool(p["correct"]) for p in r["predictions"]}


def _ac_proxy(rows):
    return {r["candidate_id"]: {e: float(c) for e, c in _corr(r).items()} for r in rows}


def _sc_proxy(rows):
    preds = {r["candidate_id"]: _pred(r) for r in rows}
    examples = sorted(next(iter(preds.values())))
    support, valid = {}, {}
    for e in examples:
        v = [p[e] for p in preds.values() if p[e] is not None]
        support[e], valid[e] = Counter(str(x) for x in v), len(v)
    return {cid: {e: (support[e][str(p[e])] / valid[e] if p[e] is not None and valid[e] else 0.0) for e in examples}
            for cid, p in preds.items()}


def _rev(cid):
    return tuple(-ord(ch) for ch in cid)


def _greedy(rows, proxy, k, accuracy_tie_break, seed):
    examples = sorted(next(iter(proxy.values())))
    cur = {e: 0.0 for e in examples}
    remaining = {r["candidate_id"]: r for r in rows}
    rng = random.Random(seed)
    chosen, steps = [], []
    for _ in range(k):
        scored = [(sum(max(cur[e], proxy[cid][e]) for e in examples) / len(examples), r) for cid, r in remaining.items()]
        best = max(s for s, _ in scored)
        tied = [r for s, r in scored if s == best]
        if accuracy_tie_break:
            win = max(tied, key=lambda r: (r["score"], _rev(r["candidate_id"])))
        else:
            win = rng.choice(sorted(tied, key=lambda r: r["candidate_id"]))
        prev = sum(cur.values()) / len(examples)
        for e in examples:
            cur[e] = max(cur[e], proxy[win["candidate_id"]][e])
        chosen.append(win)
        steps.append({"candidate_id": win["candidate_id"], "individual_score": win["score"], "marginal_gain": best - prev,
                      "objective": best})
        del remaining[win["candidate_id"]]
    return chosen, steps


def select(rows, method, k, seed=42):
    if not 0 < k <= len(rows):
        raise ValueError(f"k={k} but the pool has {len(rows)} candidates")
    if method == "top_accuracy":
        chosen = sorted(rows, key=lambda r: (-r["score"], r["candidate_id"]))[:k]
        steps = [{"candidate_id": r["candidate_id"], "individual_score": r["score"], "objective": None} for r in chosen]
    elif method in ("ac_greedy", "sc_greedy"):
        proxy = _ac_proxy(rows) if method == "ac_greedy" else _sc_proxy(rows)
        chosen, steps = _greedy(rows, proxy, k, method == "ac_greedy", seed)
    elif method == "random":
        chosen = random.Random(seed).sample(sorted(rows, key=lambda r: r["candidate_id"]), k)
        steps = [{"candidate_id": r["candidate_id"], "individual_score": r["score"], "objective": None} for r in chosen]
    else:
        raise ValueError(f"unknown selection method {method}")
    corr = {r["candidate_id"]: _corr(r) for r in rows}
    examples = sorted(next(iter(corr.values())))
    hit = sum(any(corr[r["candidate_id"]][e] for r in chosen) for e in examples) / len(examples)
    return {"method": method, "k": k, "seed": seed, "pool_size": len(rows), "construction_examples": len(examples),
            "members": [{"candidate_id": r["candidate_id"], "seed": int(r["seed"]), "sigma": float(r["sigma"]),
                         "construction_score": r["score"],
                         **({"prompt_level": r["prompt_level"], "append": r["append"]} if "append" in r else {})} for r in chosen],
            "construction_proposal_hit": hit, "steps": steps}
