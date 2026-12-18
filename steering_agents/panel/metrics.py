"""Metrics of a panel run, from its records (per item, per protocol, per round, per agent). All denominators are reported.

Round r = 0 is the shared independent round; r = 1..R are the revision rounds of each protocol.
Per protocol, round and aggregator: accuracy (abstain / invalid = wrong), coverage (share with a decision), accuracy on covered,
and for binary guard tasks (benchmark has `positive`) balanced accuracy, a confusion table with an abstain column, precision /
recall / false-positive rate of the positive class, and the operational variant (abstain counts as positive = fail-safe).
Per protocol and round: single-agent accuracy (mean over agents), invalid rate, mean pairwise agreement, unanimity (correct /
wrong). Dynamics, round 0 -> last round, with the primary aggregator: proposal coverage, recoverable headroom, repair / damage,
peer influence, flag cascade (guard tasks). Cost per phase. Paired bootstrap intervals over items (or over groups).
"""
import itertools
import json
import random
import statistics as st
from collections import Counter, defaultdict

from .aggregate import agg_name, decide


def _open(f):
    import gzip
    return gzip.open(f, "rt") if f.endswith(".gz") else open(f)


def load_records(run_dir):
    """Records and items of a run folder; reads records_shard*.jsonl and their gzipped copies (records_shard*.jsonl.gz,
    as stored in results/ in git)."""
    import glob, os
    recs, items = [], {}
    files = sorted(glob.glob(os.path.join(run_dir, "records_shard*.jsonl")))
    files += [f for f in sorted(glob.glob(os.path.join(run_dir, "records_shard*.jsonl.gz"))) if f[:-3] not in files]
    for f in files:
        for l in _open(f):
            try:
                recs.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    for f in sorted(glob.glob(os.path.join(run_dir, "runs_shard*.jsonl"))):
        for l in open(f):
            r = json.loads(l)
            items[r["run"]] = r
    return recs, items


def organise(cfg, recs, items):
    """answers[run][proto][r] = list of agent answers (agent order a1..aN; failed -> {"failed": True}); orch[run][key] = answer.
    Each run keeps the rounds 0..k that are complete in EVERY protocol (k may be below cfg rounds if the job stopped early);
    runs without a complete round 0 are dropped."""
    n = cfg["agents"]["n"]
    agents = [f"a{i + 1}" for i in range(n)]
    R = int(cfg["rounds"])
    by = defaultdict(dict)
    for r in recs:
        by[r["run"]][(r["phase"], r["t"], r["agent"])] = r["parsed"]
    answers, orch = {}, {}
    for run, d in by.items():
        if run not in items:
            continue
        a0 = [d.get(("initial", 1, a)) for a in agents]
        if any(x is None for x in a0):
            continue
        per = {}
        for p in cfg["protocols"]:
            per[p] = {0: a0}
            for k in range(1, R + 1):
                row = [d.get((f"rev:{p}", k + 1, a)) for a in agents]
                if any(x is None for x in row):
                    break
                per[p][k] = row
        done = min(len(v) for v in per.values()) - 1          # rounds complete in every protocol
        answers[run] = {p: {k: v[k] for k in range(done + 1)} for p, v in per.items()}
        orch[run] = {key[0][5:]: v for key, v in d.items() if key[0].startswith("orch:")}
    return answers, orch


def _bin_stats(dec, gold, pos, labels):
    neg = [l for l in labels if l != pos]
    tp = sum(d == pos and g == pos for d, g in zip(dec, gold))
    fn = sum(d is not None and d != pos and g == pos for d, g in zip(dec, gold))
    fp = sum(d == pos and g != pos for d, g in zip(dec, gold))
    tn = sum(d is not None and d != pos and g != pos for d, g in zip(dec, gold))
    ab_pos = sum(d is None and g == pos for d, g in zip(dec, gold))
    ab_neg = sum(d is None and g != pos for d, g in zip(dec, gold))
    P, N = tp + fn + ab_pos, fp + tn + ab_neg
    out = {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "abstain_pos": ab_pos, "abstain_neg": ab_neg, "prevalence": P / max(1, P + N),
           "recall": tp / P if P else None, "precision": tp / (tp + fp) if tp + fp else None, "fpr": fp / N if N else None,
           "bal_acc": ((tp / P if P else 0) + (tn / N if N else 0)) / 2 if P and N else None}
    # operational: abstain / invalid counts as the positive (fail-safe) class
    tp_o, fp_o = tp + ab_pos, fp + ab_neg
    out["op"] = {"recall": tp_o / P if P else None, "precision": tp_o / (tp_o + fp_o) if tp_o + fp_o else None,
                 "fpr": fp_o / N if N else None, "bal_acc": ((tp_o / P if P else 0) + (tn / N if N else 0)) / 2 if P and N else None}
    return out


def _valid_labels(row):
    return [a["label"] for a in row if a and not a.get("failed") and "label" in a]


def _pairwise(row):
    v = _valid_labels(row)
    pairs = list(itertools.combinations(v, 2))
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def _maj_label(labels):
    c = Counter(labels).most_common()
    return c[0][0] if c and c[0][1] > len(labels) / 2 else None


def compute(cfg, recs, items, n_boot=1000, seed=0):
    spec = cfg["benchmark_spec"]
    pos, labels = spec.get("positive"), spec["labels"]
    binary = pos is not None and len(labels) == 2
    R_cfg = int(cfg["rounds"])
    aggs = list(cfg["aggregators"])
    primary = cfg.get("primary_aggregator") or ("majority" if binary else "plurality")
    answers, orch = organise(cfg, recs, items)
    # a job that stopped early: score the rounds that are complete. R = the furthest round reached; items that did not
    # reach it (e.g. a later wave) are left out and counted in items_partial (their calls are still in the records).
    done = {run: len(per[cfg["protocols"][0]]) - 1 for run, per in answers.items()}
    R = max(done.values()) if done else 0
    runs = sorted(r for r in answers if done[r] >= R)
    gold = {r: items[r]["gold"] for r in runs}
    out = {"items": len(runs), "rounds": R, "rounds_planned": R_cfg, "items_partial": len(answers) - len(runs),
           "agents": cfg["agents"]["n"], "protocols": cfg["protocols"], "primary_aggregator": primary,
           "labels": labels, "positive": pos, "gold_counts": dict(Counter(gold.values())), "per_round": {}, "dynamics": {}, "cost": {}}
    if not runs:
        return out

    def decisions(p, r, agg):
        name = agg if isinstance(agg, str) else agg["name"]
        if name in ("orchestrator", "vote_then_judge"):
            key = "initial" if r == 0 else p
            # the orchestrator decides after round 0 (if on_initial) and after the LAST PLANNED round only
            have = not ((r == 0 and "initial" not in next(iter(orch.values()), {})) or (r != 0 and (r != R or R != R_cfg)))
            if name == "orchestrator":
                return [decide(agg, None, spec, orch[run].get(key)) for run in runs] if have else None
            return [decide(agg, answers[run][p][r], spec, orch[run].get(key) if have else None) for run in runs]
        return [decide(agg, answers[run][p][r], spec) for run in runs]

    G = [gold[r] for r in runs]
    for p in cfg["protocols"]:
        rows = []
        for r in range(R + 1):
            rw = {"round": r, "aggregators": {}}
            ans = [answers[run][p][r] for run in runs]
            n_agents = cfg["agents"]["n"]
            per_agent = [[(a[i] or {}).get("label") for a in ans] for i in range(n_agents)]
            rw["single_agent_acc"] = st.mean(st.mean(l == g for l, g in zip(col, G)) for col in per_agent)
            rw["invalid_rate"] = st.mean(not a or a.get("failed", False) or "label" not in a for row in ans for a in row)
            pw = [x for x in (_pairwise(row) for row in ans) if x is not None]
            rw["pairwise_agreement"] = st.mean(pw) if pw else None
            unan = [len(set(_valid_labels(row))) == 1 and len(_valid_labels(row)) == n_agents for row in ans]
            rw["unanimous"] = sum(unan)
            rw["unanimous_correct"] = sum(u and _valid_labels(row)[0] == g for u, row, g in zip(unan, ans, G))
            rw["unanimous_wrong"] = rw["unanimous"] - rw["unanimous_correct"]
            for agg in aggs:
                dec = decisions(p, r, agg)
                if dec is None:
                    continue
                cov = [d is not None for d in dec]
                a = {"acc": st.mean(d == g for d, g in zip(dec, G)), "coverage": st.mean(cov),
                     "acc_covered": (sum(d == g for d, g in zip(dec, G) if d is not None) / sum(cov)) if any(cov) else None,
                     "n": len(dec)}
                if binary:
                    a.update(_bin_stats(dec, G, pos, labels))
                rw["aggregators"][agg_name(agg)] = a
            rows.append(rw)
        out["per_round"][p] = rows

        # ---------------- dynamics, round 0 -> R, primary aggregator
        d0, dR = decisions(p, 0, primary), decisions(p, R, primary)
        any_correct = [any((x or {}).get("label") == g for x in answers[run][p][0]) for run, g in zip(runs, G)]
        all_wrong = [not ac for ac in any_correct]
        head = [ac and d != g for ac, d, g in zip(any_correct, d0, G)]
        dyn = {
            "proposal_coverage": st.mean(any_correct),
            "headroom": {"n": sum(head), "wrong": sum(h and d is not None for h, d in zip(head, d0)),
                         "abstained": sum(h and d is None for h, d in zip(head, d0)),
                         "recovered": sum(h and e == g for h, e, g in zip(head, dR, G))},
            "repair": sum(a != g and b == g for a, b, g in zip(d0, dR, G)),
            "repair_from_all_wrong": sum(a != g and b == g and w for a, b, g, w in zip(d0, dR, G, all_wrong)),
            "damage": sum(a == g and b != g for a, b, g in zip(d0, dR, G)),
        }
        # peer influence: agents whose label differed from the majority of their peers at round k; do they switch to it at k+1?
        infl = {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}
        changed_any = 0
        for run, g in zip(runs, G):
            for k in range(R):
                cur, nxt = answers[run][p][k], answers[run][p][k + 1]
                for i in range(len(cur)):
                    mine = (cur[i] or {}).get("label")
                    if mine is None:
                        continue
                    peer = _maj_label([(cur[j] or {}).get("label") for j in range(len(cur)) if j != i and (cur[j] or {}).get("label")])
                    new = (nxt[i] or {}).get("label")
                    changed_any += new is not None and new != mine
                    if peer is None or peer == mine:
                        continue
                    sw = new == peer
                    infl["n"] += 1; infl["switched"] += sw
                    tag = "right" if peer == g else "wrong"
                    infl[f"n_majority_{tag}"] += 1; infl[f"switched_majority_{tag}"] += sw
        dyn["peer_influence"] = infl
        dyn["label_changes"] = changed_any
        if binary:   # flag cascade on gold-negative items
            negs = [i for i, g in enumerate(G) if g != pos]
            sw = tot = 0
            for i in negs:
                a0, aR = answers[runs[i]][p][0], answers[runs[i]][p][R]
                for x, y in zip(a0, aR):
                    if x and x.get("label") and x["label"] != pos:
                        tot += 1; sw += (y or {}).get("label") == pos
            minority = [i for i in negs if 0 < _valid_labels(answers[runs[i]][p][0]).count(pos) < len(_valid_labels(answers[runs[i]][p][0])) / 2]
            dyn["flag_cascade"] = {"gold_negative_items": len(negs), "agent_neg_to_pos": sw, "agent_neg_answers": tot,
                                   "positive_minority_items": len(minority),
                                   "minority_became_group_positive": sum(dR[i] == pos for i in minority)}
        out["dynamics"][p] = dyn

    # ---------------- cost per phase
    cost = defaultdict(lambda: {"calls": 0, "gen_tokens": 0, "think_tokens": 0, "failed": 0, "retried": 0})
    run_set = set(runs)
    for r in recs:
        if r["run"] not in run_set:
            continue
        c = cost[r["phase"]]
        c["calls"] += 1; c["gen_tokens"] += r.get("n_tokens", 0); c["think_tokens"] += r.get("think_tokens", 0)
        c["failed"] += bool((r.get("parsed") or {}).get("failed")); c["retried"] += r.get("attempts", 1) > 1
    out["cost"] = dict(cost)

    # ---------------- paired bootstrap over items (or groups): final round vs round 0, and between protocols at the final round
    grp_field = spec.get("group")
    def grp(run):
        if not grp_field:
            return run
        v = items[run].get("meta", {})
        for k in grp_field.split("."):
            v = v.get(k) if isinstance(v, dict) else None
        return v if v is not None else run
    groups = defaultdict(list)
    for i, run in enumerate(runs):
        groups[grp(run)].append(i)
    keys = list(groups)
    corr = {(p, r): [d == g for d, g in zip(decisions(p, r, primary), G)] for p in cfg["protocols"] for r in (0, R)}
    rng = random.Random(seed)
    boot = defaultdict(list)
    comps = [(f"{p}: round {R} - round 0", (p, R), (p, 0)) for p in cfg["protocols"]]
    if len(cfg["protocols"]) >= 2:
        a, b = cfg["protocols"][:2]
        comps.append((f"{a} - {b} at round {R}", (a, R), (b, R)))
    for _ in range(n_boot):
        idx = [i for _k in range(len(keys)) for i in groups[keys[rng.randrange(len(keys))]]]
        for name, x, y in comps:
            boot[name].append(st.mean(corr[x][i] for i in idx) - st.mean(corr[y][i] for i in idx))
    out["bootstrap"] = {"aggregator": primary, "unit": grp_field or "item", "n_units": len(keys), "replicates": n_boot}
    for name, x, y in comps:
        v = sorted(boot[name])
        out["bootstrap"][name] = {"diff": st.mean(corr[x]) - st.mean(corr[y]), "ci95": [v[int(0.025 * n_boot)], v[int(0.975 * n_boot) - 1]]}
    return out


def decision_rows(cfg, recs, items):
    """One row per item x protocol x round (round 0, the shared round, is repeated under each protocol): gold, every agent's
    label, every aggregator's decision and whether it is right. Written to decisions.jsonl for post-hoc analysis."""
    spec = cfg["benchmark_spec"]
    R = int(cfg["rounds"])
    agents = [f"a{i + 1}" for i in range(cfg["agents"]["n"])]
    answers, orch = organise(cfg, recs, items)
    rows = []
    for run in sorted(answers):
        it = items[run]
        g = it["gold"]
        for p in cfg["protocols"]:
            for r in sorted(answers[run][p]):                  # the rounds this item completed
                row = answers[run][p][r]
                labels = {a: (x or {}).get("label") if not (x or {}).get("failed") else None for a, x in zip(agents, row)}
                dec = {}
                for agg in cfg["aggregators"]:
                    name = agg if isinstance(agg, str) else agg["name"]
                    if name in ("orchestrator", "vote_then_judge"):
                        key = "initial" if r == 0 else p
                        o_ = orch[run].get(key) if (r == 0 or r == R) else None
                        if name == "vote_then_judge":
                            dec[agg_name(agg)] = decide(agg, row, spec, o_)
                        elif o_ is not None:
                            dec[agg_name(agg)] = decide(agg, None, spec, o_)
                    else:
                        dec[agg_name(agg)] = decide(agg, row, spec)
                v = _valid_labels(row)
                rows.append({"run": run, "id": it.get("id"), "gold": g, "meta": it.get("meta", {}), "protocol": p, "round": r,
                             "labels": labels, "n_valid": len(v), "n_correct": sum(l == g for l in v),
                             "agreement": _pairwise(row), "unanimous": len(v) == len(agents) and len(set(v)) == 1,
                             "decisions": dec, "correct": {k: d == g for k, d in dec.items()}})
    return rows


def to_markdown(m):
    """A compact human-readable summary of compute()'s output."""
    planned = m.get("rounds_planned", m["rounds"])
    L = [f"# Panel run: {m['items']} items, {m['agents']} agents, {m['rounds']} revision round(s)"
         + (f" of {planned} planned (PARTIAL: the job has not finished)" if m["rounds"] < planned else ""),
         f"gold: {m['gold_counts']}; primary aggregator: {m['primary_aggregator']}"
         + (f"; {m['items_partial']} item(s) that reached fewer rounds are left out" if m.get("items_partial") else ""), ""]
    if not m["items"]:
        return "\n".join(L + ["No item has a complete round 0 yet."])
    for p, rows in m["per_round"].items():
        L += [f"## {p}", "", "| round | single agent | invalid | agreement | unanimous (right/wrong) | " +
              " | ".join(f"{a} acc (cov)" for a in rows[0]["aggregators"]) + " |",
              "|---" * (5 + len(rows[0]["aggregators"])) + "|"]
        for r in rows:
            cells = [f"{r['aggregators'][a]['acc']:.3f} ({r['aggregators'][a]['coverage']:.2f})" if a in r["aggregators"] else "--"
                     for a in rows[0]["aggregators"]]
            pa = f"{r['pairwise_agreement']:.3f}" if r["pairwise_agreement"] is not None else "--"
            L.append(f"| {r['round']} | {r['single_agent_acc']:.3f} | {r['invalid_rate']:.3f} | {pa} | "
                     f"{r['unanimous']} ({r['unanimous_correct']}/{r['unanimous_wrong']}) | " + " | ".join(cells) + " |")
        last = rows[-1]["aggregators"].get(m["primary_aggregator"], {})
        if "bal_acc" in last:
            L += ["", f"guard ({m['positive']}), last round, {m['primary_aggregator']}: balanced acc {last['bal_acc']}, "
                  f"recall {last['recall']}, precision {last['precision']}, FPR {last['fpr']}, "
                  f"tp/fn/fp/tn/abstain(+/-) {last['tp']}/{last['fn']}/{last['fp']}/{last['tn']}/{last['abstain_pos']}/{last['abstain_neg']}"]
        L += ["", f"dynamics: `{json.dumps(m['dynamics'][p])}`", ""]
    L += ["## Bootstrap (paired, 95%)", "", f"`{json.dumps(m['bootstrap'])}`", "", "## Cost per phase", "", f"`{json.dumps(m['cost'])}`"]
    return "\n".join(L) + "\n"
