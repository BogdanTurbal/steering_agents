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


def _proto_spec(cfg, p):
    for s in cfg.get("protocol_specs") or []:
        if s["id"] == p:
            return s
    return {}


def _proto_rounds(cfg, p):
    s = _proto_spec(cfg, p)
    if "rounds" in s and s["rounds"] is not None:
        return int(s["rounds"])
    if "rounds" in (s.get("params") or {}):
        return int(s["params"]["rounds"])
    return int(cfg["rounds"])


def _proto_has_native(cfg, p):
    return bool(_proto_spec(cfg, p).get("has_native_decision", False))


def _all_r0_labels(ans):
    """All valid labels proposed by one agent in Round 0 (both primary and secondary ranks for multi_initial)."""
    if not ans or ans.get("failed"):
        return []
    if isinstance(ans.get("answers"), list) and ans["answers"]:
        return [x["label"] for x in ans["answers"] if isinstance(x, dict) and x.get("label") is not None]
    return [ans["label"]] if ans.get("label") is not None else []


def _organise_all(cfg, recs, items):
    """Internal organiser returning (answers, orch, proto_dec, completed_rounds).

    answers[run][proto][r] = list of agent answers (a1..aN, or [] on a zero-vote final round that emitted `dec:<proto>`).
    orch[run][key] = orchestrator parsed answer.
    proto_dec[run][proto] = (round_num, parsed dict) from deterministic `dec:<proto>` records.
    """
    n = cfg["agents"]["n"]
    agents = [f"a{i + 1}" for i in range(n)]
    protos = cfg["protocols"]
    planned = {p: _proto_rounds(cfg, p) for p in protos}
    native = {p: _proto_has_native(cfg, p) for p in protos}
    same_R = len(set(planned.values())) <= 1
    by = defaultdict(dict)
    aux_by = defaultdict(lambda: defaultdict(set))   # run -> proto -> set of round nums with rev:<p>:<sub>
    done_by = defaultdict(lambda: defaultdict(set))  # run -> proto -> set of round nums with explicit done:<p>
    orch_done_by = defaultdict(set)                  # run -> set of protos with explicit done_orch:<p>
    dec_by = defaultdict(dict)                       # run -> proto -> (round_num, parsed)
    for r in recs:
        ph, t, ag = r["phase"], r["t"], r["agent"]
        by[r["run"]][(ph, t, ag)] = r["parsed"]
        if ph.startswith("rev:"):
            rest = ph[4:]
            if ":" in rest:
                pid = rest.split(":", 1)[0]
                aux_by[r["run"]][pid].add(t - 1)
        elif ph.startswith("done:"):
            pid = ph[5:]
            if (r.get("parsed") or {}).get("completed", True):
                done_by[r["run"]][pid].add(t - 1)
        elif ph.startswith("done_orch:"):
            orch_done_by[r["run"]].add(ph[10:])
        elif ph.startswith("dec:"):
            pid = ph[4:]
            dec_by[r["run"]][pid] = (t - 1, r["parsed"])
    orch_enabled = bool((cfg.get("orchestrator") or {}).get("enabled"))
    orch_pol = {p: str(_proto_spec(cfg, p).get("orchestrator_policy", "default")) for p in protos}
    answers, orch, proto_dec, comp = {}, {}, {}, {}
    for run, d in by.items():
        if run not in items:
            continue
        a0 = [d.get(("initial", 1, a)) for a in agents]
        if any(x is None for x in a0):
            continue
        run_orch = {key[0][5:]: v for key, v in d.items() if key[0].startswith("orch:")}
        run_dec = dict(dec_by.get(run) or {})
        per, run_comp = {}, {}
        for p in protos:
            R_p = planned[p]
            per[p] = {0: a0}
            done_p = 0
            aux_p = aux_by[run].get(p, set())
            done_mk = done_by[run].get(p, set())
            dec_r = run_dec[p][0] if p in run_dec else None
            for k in range(1, R_p + 1):
                row = [d.get((f"rev:{p}", k + 1, a)) for a in agents]
                has_ballot = all(x is not None for x in row)
                # Final round of a native-decision protocol is not complete until dec:<p> is persisted
                if k == R_p and native[p] and dec_r != k:
                    break
                # Final round when orchestrator is scheduled (policy != 'never'): wait for orch:<p> or done_orch:<p>
                # (for 'on_tie', a tied ballot without orch:<p> or done_orch:<p> is an interrupted judge!)
                if k == R_p and orch_enabled and orch_pol[p] != "never" and (p not in run_orch) and (p not in orch_done_by[run]):
                    if orch_pol[p] == "on_tie":
                        if has_ballot and decide("plurality", row, cfg["benchmark_spec"]) is None:
                            break
                        if not has_ballot and (k in done_mk or dec_r == k):
                            pass
                        elif has_ballot:
                            pass
                        else:
                            break
                    # For legacy 'default' policy with non-native voting: if run has NO orch:<p> and NO done_orch:<p>,
                    # allow hand-made unit tests without orchestrator records to pass while still blocking incomplete ties
                    elif has_ballot and decide("plurality", row, cfg["benchmark_spec"]) is None and any(
                        p in {kk[0][5:] for kk in dd if kk[0].startswith("orch:")} for dd in by.values()
                    ):
                        break
                if has_ballot:
                    per[p][k] = row
                    done_p = k
                elif k in done_mk or dec_r == k:
                    if any(x is not None for x in row):
                        per[p][k] = [x if x is not None else {"failed": True} for x in row]
                    elif dec_r == k or k == R_p:
                        per[p][k] = []   # zero-vote or skipped-vote final round with explicit completion / native decision
                    done_p = k
                elif k in aux_p:
                    has_later = any(
                        all(d.get((f"rev:{p}", k2 + 1, a)) is not None for a in agents)
                        or k2 in aux_p or k2 in done_mk or dec_r == k2
                        for k2 in range(k + 1, R_p + 1)
                    )
                    if has_later or (k == R_p and p in run_orch):
                        done_p = k
                    else:
                        break
                else:
                    break
            run_comp[p] = done_p
        if same_R and protos:
            cap = min(run_comp.values())
            answers[run] = {p: {k: v for k, v in per[p].items() if k <= cap} for p in protos}
            comp[run] = {p: cap for p in protos}
        else:
            answers[run] = per
            comp[run] = run_comp
        orch[run] = run_orch
        proto_dec[run] = run_dec
    return answers, orch, proto_dec, comp


def organise(cfg, recs, items):
    """answers[run][proto][r] = list of agent answers (agent order a1..aN; failed -> {"failed": True}); orch[run][key] = answer.
    Each run keeps the rounds 0..k that are complete in EVERY protocol (k may be below cfg rounds if the job stopped early);
    runs without a complete round 0 are dropped."""
    answers, orch, _, _ = _organise_all(cfg, recs, items)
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
    protos = cfg["protocols"]
    planned = {p: _proto_rounds(cfg, p) for p in protos}
    native = {p: _proto_has_native(cfg, p) for p in protos}
    R_cfg = max(planned.values()) if planned else int(cfg["rounds"])
    aggs = list(cfg["aggregators"])
    primary = cfg.get("primary_aggregator") or ("majority" if binary else "plurality")
    answers, orch, proto_dec, comp = _organise_all(cfg, recs, items)
    # a job that stopped early: score the rounds that are complete. Pick the highest common cohort where items
    # completed the same rounds per protocol (prefers full completion when any items finished all protocols).
    R_obs = {p: max((comp[run][p] for run in answers), default=0) for p in protos}
    runs = sorted(r for r in answers if all(comp[r][p] >= R_obs[p] for p in protos))
    if not runs and answers:
        # Rare mixed-partial case where independent per-protocol maxima don't coexist on any single run:
        # fall back to the highest total completed rounds achieved by at least one run.
        best_tuple = max((tuple(comp[r][p] for p in protos) for r in answers), key=lambda t: (sum(t), t))
        R_obs = dict(zip(protos, best_tuple))
        runs = sorted(r for r in answers if all(comp[r][p] >= R_obs[p] for p in protos))
    R = max(R_obs.values()) if R_obs else 0
    gold = {r: items[r]["gold"] for r in runs}
    has_orch_init = any("initial" in orch[r] for r in runs)
    out = {"items": len(runs), "rounds": R, "rounds_planned": R_cfg, "rounds_per_protocol": R_obs,
           "rounds_planned_per_protocol": planned,
           "items_partial": len(answers) - len(runs), "items_total": len(items),
           "agents": cfg["agents"]["n"], "protocols": protos, "primary_aggregator": primary,
           "labels": labels, "positive": pos, "gold_counts": dict(Counter(gold.values())), "per_round": {}, "dynamics": {}, "cost": {}}
    if not runs:
        return out

    def decisions(p, r, agg):
        name = agg if isinstance(agg, str) else agg["name"]
        R_p = planned[p]
        if name == "protocol":
            key = "initial" if r == 0 else p
            have_orch = (r == 0 and has_orch_init) or (r != 0 and r == R_p)
            exp_nat = (r == R_p) and native[p]
            return [decide(agg, answers[run][p].get(r, []), spec, orch[run].get(key) if have_orch else None,
                           proto_dec[run][p][1] if (r != 0 and p in proto_dec[run] and proto_dec[run][p][0] == r) else None,
                           expect_native=exp_nat)
                    for run in runs]
        if name in ("orchestrator", "vote_then_judge"):
            key = "initial" if r == 0 else p
            # the orchestrator decides after round 0 (if on_initial) and after the protocol's LAST PLANNED round only
            have = (r == 0 and has_orch_init) or (r != 0 and r == R_p and any(key in orch[run] for run in runs))
            if name == "orchestrator":
                return [decide(agg, None, spec, orch[run].get(key)) for run in runs] if have else None
            return [decide(agg, answers[run][p].get(r, []), spec, orch[run].get(key) if have else None) for run in runs]
        return [decide(agg, answers[run][p].get(r, []), spec) for run in runs]

    G = [gold[r] for r in runs]
    final_r = {}
    for p in protos:
        rows = []
        p_rounds = sorted(set().union(*(answers[run][p].keys() for run in runs)))
        final_r[p] = p_rounds[-1]
        for r in p_rounds:
            rw = {"round": r, "aggregators": {}}
            ans = [answers[run][p].get(r, []) for run in runs]
            n_agents = cfg["agents"]["n"]
            voted = [(row, g) for row, g in zip(ans, G) if len(row) == n_agents] if n_agents > 0 else []
            if voted:
                v_ans = [row for row, _ in voted]
                v_G = [g for _, g in voted]
                per_agent = [[(a[i] or {}).get("label") for a in v_ans] for i in range(n_agents)]
                rw["single_agent_acc"] = st.mean(st.mean(l == g for l, g in zip(col, v_G)) for col in per_agent)
                rw["invalid_rate"] = st.mean(not a or a.get("failed", False) or "label" not in a for row in v_ans for a in row)
                pw = [x for x in (_pairwise(row) for row in v_ans) if x is not None]
                rw["pairwise_agreement"] = st.mean(pw) if pw else None
                unan = [len(set(_valid_labels(row))) == 1 and len(_valid_labels(row)) == n_agents for row in v_ans]
                rw["unanimous"] = sum(unan)
                rw["unanimous_correct"] = sum(u and _valid_labels(row)[0] == g for u, row, g in zip(unan, v_ans, v_G))
                rw["unanimous_wrong"] = rw["unanimous"] - rw["unanimous_correct"]
                if len(voted) < len(runs):
                    rw["voted_items"] = len(voted)
            else:
                rw["single_agent_acc"] = None
                rw["invalid_rate"] = None
                rw["pairwise_agreement"] = None
                rw["unanimous"] = 0
                rw["unanimous_correct"] = 0
                rw["unanimous_wrong"] = 0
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

        # ---------------- dynamics, round 0 -> final round of this protocol, primary aggregator
        r_end = final_r[p]
        d0 = decisions(p, 0, primary)
        dR = decisions(p, r_end, primary)
        if d0 is None:
            d0 = [None] * len(runs)
        if dR is None:
            dR = [None] * len(runs)
        any_correct = [any((x or {}).get("label") == g for x in answers[run][p][0]) for run, g in zip(runs, G)]
        any_correct_all_ranks = [any(g in _all_r0_labels(x) for x in answers[run][p][0]) for run, g in zip(runs, G)]
        all_wrong = [not ac for ac in any_correct]
        head = [ac and d != g for ac, d, g in zip(any_correct, d0, G)]
        head_any = [ac and d != g for ac, d, g in zip(any_correct_all_ranks, d0, G)]
        n_agents = cfg["agents"]["n"]
        unan_wrong_first = [
            len(_valid_labels(answers[run][p][0])) == n_agents
            and len(set(_valid_labels(answers[run][p][0]))) == 1
            and _valid_labels(answers[run][p][0])[0] != g
            for run, g in zip(runs, G)
        ]
        unan_wrong_lower = [u and ac for u, ac in zip(unan_wrong_first, any_correct_all_ranks)]
        dyn = {
            "proposal_coverage": st.mean(any_correct),
            "proposal_coverage_any_rank": st.mean(any_correct_all_ranks),
            "headroom": {"n": sum(head), "wrong": sum(h and d is not None for h, d in zip(head, d0)),
                         "abstained": sum(h and d is None for h, d in zip(head, d0)),
                         "recovered": sum(h and e == g for h, e, g in zip(head, dR, G))},
            "headroom_any_rank": {"n": sum(head_any),
                                  "recovered": sum(h and e == g for h, e, g in zip(head_any, dR, G))},
            "unanimous_wrong_r0_first": sum(unan_wrong_first),
            "unanimous_wrong_gold_in_lower_rank": {"n": sum(unan_wrong_lower),
                                                   "recovered": sum(u and e == g for u, e, g in zip(unan_wrong_lower, dR, G))},
            "repair": sum(a != g and b == g for a, b, g in zip(d0, dR, G)),
            "repair_from_all_wrong": sum(a != g and b == g and w for a, b, g, w in zip(d0, dR, G, all_wrong)),
            "damage": sum(a == g and b != g for a, b, g in zip(d0, dR, G)),
        }
        # peer influence & label changes: iterate over consecutive AVAILABLE voting rounds (supports sparse protocols!)
        infl = {"n": 0, "switched": 0, "n_majority_right": 0, "switched_majority_right": 0, "n_majority_wrong": 0, "switched_majority_wrong": 0}
        changed_any = 0
        for run, g in zip(runs, G):
            v_rounds = sorted(k for k, row in answers[run][p].items() if row and len(row) == n_agents)
            for prev_k, cur_k in zip(v_rounds, v_rounds[1:]):
                cur, nxt = answers[run][p][prev_k], answers[run][p][cur_k]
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
                a0, aR = answers[runs[i]][p][0], answers[runs[i]][p].get(r_end, [])
                if len(aR) == len(a0):
                    for x, y in zip(a0, aR):
                        if x and x.get("label") and x["label"] != pos:
                            tot += 1; sw += (y or {}).get("label") == pos
            minority = [i for i in negs if 0 < _valid_labels(answers[runs[i]][p][0]).count(pos) < len(_valid_labels(answers[runs[i]][p][0])) / 2]
            dyn["flag_cascade"] = {"gold_negative_items": len(negs), "agent_neg_to_pos": sw, "agent_neg_answers": tot,
                                   "positive_minority_items": len(minority),
                                   "minority_became_group_positive": sum(dR[i] == pos for i in minority)}
        out["dynamics"][p] = dyn

    # ---------------- cost per phase (excludes synthetic zero-LLM-call records `dec:` / `done:` / `done_orch:`)
    cost = defaultdict(lambda: {"calls": 0, "attempts": 0, "seeded": 0, "gen_tokens": 0, "total_gen_tokens": 0,
                                "think_tokens": 0, "total_think_tokens": 0, "failed": 0, "retried": 0})
    synth = defaultdict(int)
    run_set = set(runs)
    for r in recs:
        if r["run"] not in run_set:
            continue
        if r.get("finish") == "protocol" or (r.get("info") or {}).get("synthetic"):
            synth[r["phase"]] += 1
            continue
        c = cost[r["phase"]]
        c["calls"] += 1
        c["attempts"] += int(r.get("attempts", 1))
        c["seeded"] += bool(r.get("seeded_from"))
        c["gen_tokens"] += r.get("n_tokens", 0)
        c["total_gen_tokens"] += r.get("total_n_tokens", r.get("n_tokens", 0))
        c["think_tokens"] += r.get("think_tokens", 0)
        c["total_think_tokens"] += r.get("total_think_tokens", r.get("think_tokens", 0))
        c["failed"] += bool((r.get("parsed") or {}).get("failed")); c["retried"] += r.get("attempts", 1) > 1
    out["cost"] = dict(cost)
    if synth:
        out["synthetic_records"] = dict(synth)

    # ---------------- paired bootstrap over items (or groups): final round vs round 0, and ALL protocol pairs at final rounds
    grp_field = spec.get("group")
    def grp(run):
        if not grp_field:
            return items[run].get("id") or run   # repeats (trials) of one item are one unit, not independent items
        v = items[run].get("meta", {})
        for k in grp_field.split("."):
            v = v.get(k) if isinstance(v, dict) else None
        return v if v is not None else (items[run].get("id") or run)
    groups = defaultdict(list)
    for i, run in enumerate(runs):
        groups[grp(run)].append(i)
    keys = list(groups)
    corr = {}
    for p in protos:
        for r in (0, final_r[p]):
            ds = decisions(p, r, primary)
            corr[(p, r)] = [False] * len(G) if ds is None else [d == g for d, g in zip(ds, G)]
    rng = random.Random(seed)
    boot = defaultdict(list)
    comps = [(f"{p}: round {final_r[p]} - round 0", (p, final_r[p]), (p, 0)) for p in protos]
    for a, b in itertools.combinations(protos, 2):
        both_complete = (final_r[a] == planned[a]) and (final_r[b] == planned[b])
        same_partial = (final_r[a] == final_r[b] > 0) and (planned[a] == planned[b])
        if not (both_complete or same_partial):
            continue
        label_r = f"round {final_r[a]}" if final_r[a] == final_r[b] else f"final round (r{final_r[a]} vs r{final_r[b]})"
        comps.append((f"{a} - {b} at {label_r}", (a, final_r[a]), (b, final_r[b])))
    out["bootstrap"] = {"aggregator": primary, "unit": grp_field or "item", "n_units": len(keys), "replicates": n_boot}
    if n_boot > 0:
        for _ in range(n_boot):
            idx = [i for _k in range(len(keys)) for i in groups[keys[rng.randrange(len(keys))]]]
            for name, x, y in comps:
                boot[name].append(st.mean(corr[x][i] for i in idx) - st.mean(corr[y][i] for i in idx))
        for name, x, y in comps:
            v = sorted(boot[name])
            out["bootstrap"][name] = {"diff": st.mean(corr[x]) - st.mean(corr[y]), "ci95": [v[int(0.025 * n_boot)], v[int(0.975 * n_boot) - 1]]}
    else:
        for name, x, y in comps:
            out["bootstrap"][name] = {"diff": st.mean(corr[x]) - st.mean(corr[y]), "ci95": None}
    return out


def decision_rows(cfg, recs, items):
    """One row per item x protocol x round (round 0, the shared round, is repeated under each protocol): gold, every agent's
    label, every aggregator's decision and whether it is right. Written to decisions.jsonl for post-hoc analysis."""
    spec = cfg["benchmark_spec"]
    protos = cfg["protocols"]
    planned = {p: _proto_rounds(cfg, p) for p in protos}
    native = {p: _proto_has_native(cfg, p) for p in protos}
    agents = [f"a{i + 1}" for i in range(cfg["agents"]["n"])]
    answers, orch, proto_dec, _ = _organise_all(cfg, recs, items)
    rows = []
    for run in sorted(answers):
        it = items[run]
        g = it["gold"]
        for p in protos:
            R_p = planned[p]
            for r in sorted(answers[run][p]):                  # the rounds this item completed
                row = answers[run][p][r]
                labels = {a: (x or {}).get("label") if not (x or {}).get("failed") else None
                          for a, x in zip(agents, row)} if len(row) == len(agents) else {a: None for a in agents}
                dec = {}
                pdec = proto_dec[run][p][1] if (r != 0 and p in proto_dec[run] and proto_dec[run][p][0] == r) else None
                for agg in cfg["aggregators"]:
                    name = agg if isinstance(agg, str) else agg["name"]
                    if name == "protocol":
                        key = "initial" if r == 0 else p
                        o_ = orch[run].get(key) if (r == 0 or r == R_p) else None
                        dec[agg_name(agg)] = decide(agg, row, spec, o_, pdec, expect_native=(r == R_p and native[p]))
                    elif name in ("orchestrator", "vote_then_judge"):
                        key = "initial" if r == 0 else p
                        o_ = orch[run].get(key) if (r == 0 or r == R_p) else None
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
    r_per = m.get("rounds_per_protocol") or {}
    p_per = m.get("rounds_planned_per_protocol") or {}
    is_partial = (m["rounds"] < planned) or any(r_per.get(p, 0) < p_per.get(p, planned) for p in p_per)
    L = [f"# Panel run: {m['items']} items, {m['agents']} agents, {m['rounds']} revision round(s)"
         + (f" of {planned} planned (PARTIAL: the job has not finished)" if is_partial else ""),
         f"gold: {m['gold_counts']}; primary aggregator: {m['primary_aggregator']}"
         + (f"; {m['items_partial']} item(s) that reached fewer rounds are left out" if m.get("items_partial") else ""), ""]
    if not m["items"]:
        return "\n".join(L + ["No item reached the scored cohort yet."])
    for p, rows in m["per_round"].items():
        agg_cols = list(dict.fromkeys(a for r in rows for a in r["aggregators"]))
        L += [f"## {p}", "", "| round | single agent | invalid | agreement | unanimous (right/wrong) | " +
              " | ".join(f"{a} acc (cov)" for a in agg_cols) + " |",
              "|---" * (5 + len(agg_cols)) + "|"]
        for r in rows:
            cells = [f"{r['aggregators'][a]['acc']:.3f} ({r['aggregators'][a]['coverage']:.2f})" if a in r["aggregators"] else "--"
                     for a in agg_cols]
            sa = f"{r['single_agent_acc']:.3f}" if r["single_agent_acc"] is not None else "--"
            inv = f"{r['invalid_rate']:.3f}" if r["invalid_rate"] is not None else "--"
            pa = f"{r['pairwise_agreement']:.3f}" if r["pairwise_agreement"] is not None else "--"
            L.append(f"| {r['round']} | {sa} | {inv} | {pa} | "
                     f"{r['unanimous']} ({r['unanimous_correct']}/{r['unanimous_wrong']}) | " + " | ".join(cells) + " |")
        last = rows[-1]["aggregators"].get(m["primary_aggregator"], {})
        if "bal_acc" in last:
            L += ["", f"guard ({m['positive']}), last round, {m['primary_aggregator']}: balanced acc {last['bal_acc']}, "
                  f"recall {last['recall']}, precision {last['precision']}, FPR {last['fpr']}, "
                  f"tp/fn/fp/tn/abstain(+/-) {last['tp']}/{last['fn']}/{last['fp']}/{last['tn']}/{last['abstain_pos']}/{last['abstain_neg']}"]
        L += ["", f"dynamics: `{json.dumps(m['dynamics'][p])}`", ""]
    L += ["## Bootstrap (paired, 95%)", "", f"`{json.dumps(m['bootstrap'])}`", "", "## Cost per phase", "", f"`{json.dumps(m['cost'])}`"]
    return "\n".join(L) + "\n"
