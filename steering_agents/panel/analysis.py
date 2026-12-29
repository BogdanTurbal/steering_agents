"""Load a panel run folder into pandas tables for post-hoc analysis.

    from steering_agents.panel.analysis import load_run
    run = load_run("experiments/religion_debate_20261208_120000/panel")
    run.calls        # one row per model call (agents and orchestrator)
    run.decisions    # one row per item x protocol x round: agents' labels and every aggregator's decision
    run.items        # one row per item: id, gold, meta
    run.config, run.metrics

calls columns: run, id, gold, phase, t, round (0 = shared independent round), protocol (None in round 0), agent, label,
correct, failed, every other parsed answer field (rationale, ...), answer (raw reply after the reasoning), think (private
reasoning), system, user (the exact prompt), peers ({"Agent B": "a3", ...}: who was shown as which letter, debate only),
members (orchestrator: {"Member A": "a2", ...}), seed, attempts, n_tokens, think_tokens, finish, discarded (unparsable
replies that were re-sampled), and meta.<field> for every item meta field. prev_label is the same agent's label in the
previous round of the same protocol (round 0 for revision round 1), so `changed = label != prev_label`.
decisions columns: run, id, gold, protocol, round, labels.<agent>, n_valid, n_correct, agreement, unanimous,
dec.<aggregator>, correct.<aggregator>, meta.<field>.
think / system / user are empty if the run used --no-save-logs.
"""
import json
import os
from types import SimpleNamespace

import pandas as pd

from . import metrics as M


def _flatten(prefix, d):
    return {f"{prefix}.{k}": v for k, v in (d or {}).items()}


def load_run(run_dir, recompute=True):
    """recompute=True rebuilds the decision table from the records (needed for runs made before decisions.jsonl existed)."""
    cfg = json.load(open(os.path.join(run_dir, "panel_config.json")))
    recs, items = M.load_records(run_dir)
    # the last record per key wins (a resumed run may repeat a key)
    recs = list({r["key"]: r for r in recs}.values())

    item_rows = [{"run": k, "id": v.get("id"), "gold": v.get("gold"), **_flatten("meta", v.get("meta"))} for k, v in items.items()]
    item_df = pd.DataFrame(item_rows)

    rows = []
    reserved = {"run", "id", "gold", "phase", "t", "round", "protocol", "subphase", "agent", "label", "failed",
                "answer", "think", "system", "user", "peers", "members", "seed", "attempts", "n_tokens",
                "think_tokens", "finish", "discarded", "correct", "prev_label", "synthetic"}
    for r in recs:
        if r["phase"].startswith("done:") or r.get("finish") == "protocol" or (r.get("info") or {}).get("synthetic"):
            continue
        it = items.get(r["run"], {})
        p = r.get("parsed") or {}
        info = r.get("info") or {}
        phase = r["phase"]
        rnd = info.get("round", 0 if phase in ("initial", "orch:initial") else r["t"] - 1)
        if "protocol" in info:
            proto = info["protocol"]
        elif phase.startswith(("rev:", "orch:", "dec:")) and phase != "orch:initial":
            proto = phase.split(":", 2)[1]
        else:
            proto = None
        msgs = r.get("messages") or []
        extra_parsed = {(f"parsed.{k}" if k in reserved else k): v for k, v in p.items() if k not in ("label", "failed")}
        row = {"run": r["run"], "id": it.get("id"), "gold": it.get("gold"), "phase": phase, "t": r["t"], "round": rnd,
               "protocol": proto, "subphase": info.get("subphase"), "agent": r["agent"], "label": None if p.get("failed") else p.get("label"),
               "failed": bool(p.get("failed")),
               **extra_parsed,
               "answer": r.get("answer"), "think": r.get("think", ""),
               "system": next((m["content"] for m in msgs if m["role"] == "system"), ""),
               "user": next((m["content"] for m in msgs if m["role"] == "user"), ""),
               "peers": info.get("peers"), "members": info.get("members"),
               "seed": r.get("seed"), "attempts": r.get("attempts"), "n_tokens": r.get("n_tokens"),
               "think_tokens": r.get("think_tokens"), "finish": r.get("finish"), "discarded": r.get("discarded", []),
               **_flatten("meta", it.get("meta"))}
        row["correct"] = (row["label"] == row["gold"]) if row["label"] is not None else None
        rows.append(row)
    # previous label of the same agent in the same protocol (round 0 is shared by every protocol); computed on the raw rows
    # because pandas turns the round-0 protocol None into NaN
    def _is_primary_vote(x):
        return x["phase"] == "initial" or (x["phase"].startswith("rev:") and not x.get("subphase") and x["phase"].count(":") == 1)

    lab = {(x["run"], x["round"], x["protocol"], x["agent"]): x["label"] for x in rows if _is_primary_vote(x)}
    for x in rows:
        x["prev_label"] = (None if not _is_primary_vote(x) or x["round"] == 0 else
                           lab.get((x["run"], x["round"] - 1, None if x["round"] == 1 else x["protocol"], x["agent"])))
    calls = pd.DataFrame(rows)
    if len(calls):
        calls = calls.sort_values(["run", "t", "phase", "agent"]).reset_index(drop=True)

    dpath = os.path.join(run_dir, "decisions.jsonl")
    if recompute or not os.path.exists(dpath):
        drows = M.decision_rows(cfg, recs, items)
    else:
        drows = [json.loads(l) for l in open(dpath)]
    decisions = pd.DataFrame([{**{k: v for k, v in d.items() if k not in ("labels", "decisions", "correct", "meta")},
                               **_flatten("labels", d["labels"]), **_flatten("dec", d["decisions"]),
                               **_flatten("correct", d["correct"]), **_flatten("meta", d.get("meta"))} for d in drows])
    mpath = os.path.join(run_dir, "metrics.json")
    return SimpleNamespace(config=cfg, calls=calls, decisions=decisions, items=item_df,
                           metrics=json.load(open(mpath)) if os.path.exists(mpath) else None, dir=run_dir)
