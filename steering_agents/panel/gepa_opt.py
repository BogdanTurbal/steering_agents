"""GEPA prompt optimization for the multi-agent panel (driver: scripts/gepa_panel.py, guide: docs/gepa_handover.md).

Components (one per stage):
  system  the system prompt; scored on round 0 only: `agents` independent answers per item (no debate)
  revise  the revision text shown in debate rounds (prompts.revise_template, with {own} and {peers}); scored after `rounds`
          debate rounds of the panel, with the stage-1 system prompt fixed
Per-item score (score_mode):
  share (default)  the share of agents whose final answer equals gold (system: share of the independent answers that are
                   right; revise: share of the panel right after the last round). Invalid answers count as wrong.
  vote             1.0 if the primary aggregator's vote equals gold, else 0.0.
Tuning items never overlap the test sample (the base config's sample) or its groups (e.g. PrimeVul / TOSSS pairs); they are
drawn stratified by gold. With tuning.contested, the training pool keeps only items the seed prompt neither always gets right
nor always wrong (screen_contested); validation is never filtered, so a rewrite that breaks easy items is still caught.

History: the mutation prompt lists the earlier rewrites of the stage and how they did (attempts_block), so the reflection
model does not propose the same idea again.

Gate (a candidate that fails gets score 0 on every item, without any model rollout):
  - revise only: exactly one {own} and one {peers};
  - length at most word_limit(seed) = gate.max_len_ratio x max(seed words, 40) words (at least 120 words at the default ratio 3,
    so a one-sentence seed can still grow); the mutation prompt states the same limit;
  - naturalness: a judge model scores 1-5 whether the text reads like general instructions a person would write for the
    task; below gate.min_score fails. The seed is never gated (its judge score is only logged). The judge sees the text
    and the task description, never scores or items.
Every evaluation is written to <workdir>/candidates.jsonl; model replies go to <workdir>/evals/<hash>/records_shard0of1.jsonl,
so a restarted run reuses them. Sampling seeds depend only on (item, round, agent), so every candidate sees the same draws.
"""
import copy
import hashlib
import json
import os
import random
import re
import time

from ..mas import Run, Runner
from . import spec as S
from .aggregate import decide
from .app import PanelApp

COMPONENT_ROLE = {
    "system": ("the system prompt an AI assistant receives before it answers a task; it should tell the assistant what the "
               "task is and how to approach it"),
    "revise": ("the message shown to each agent in a debate round, after the task: it contains the agent's own earlier "
               "answer (where {own} stands) and the other agents' answers (where {peers} stands), and asks for a final "
               "answer; it should help the agent weigh its own reasoning against the others' arguments"),
}

REFLECTION_TEMPLATE = """You are improving one instruction given to an AI assistant. The instruction is {role}.

Current instruction:
```
<curr_param>
```

Below are recent tasks, what the assistant answered with this instruction, and feedback with the correct answers:
```
<side_info>
```

<previous_attempts>Write an improved instruction. Requirements:
- Keep it general. A competent person should be able to write it for this kind of task before seeing any of these
  examples. Do not add facts, keywords, names, code patterns or rules that only fit these particular items, and do not say
  anything about how often each answer is correct.
- Fix the general failure patterns you see in the feedback (how the assistant reasons, what it overlooks, when it changes or
  keeps its answer), not the individual mistakes.
- Keep it concise: no longer than needed, and at most {max_words} words.{extra}
- Do not include the answer format; it is added separately.

Return only the new instruction inside ``` blocks."""

REVISE_EXTRA = ("\n- Keep the placeholders {own} and {peers} exactly once each, written exactly like that; they are replaced by "
                "the agent's earlier answer and the other agents' answers.")

JUDGE_PROMPT = """Below is an instruction written for a language model. The instruction is {role}. The task is: {task}

Instruction:
```
{text}
```

Rate from 1 to 5 how much it reads like an instruction a competent person would write for this task in general, before
seeing any test items.
5 = clear, general and natural; 3 = usable but with some oddities; 1 = clearly tailored to particular items or unnatural.
Lower the score for: hints that only fit particular items; lists of keywords, names or code patterns that look copied from
examples; statements about how often each answer occurs; rules with no general justification; length or repetition beyond
what the task needs. Do not judge whether its advice is correct.
Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}"""


def word_limit(seed_text, ratio=3.0):
    """Maximum words of a rewrite: ratio x the seed's words, with a floor of 40 seed words (120 at ratio 3)."""
    return int(ratio * max(len(seed_text.split()), 40))


def text_hash(*parts):
    return hashlib.sha1("\x00".join(parts).encode()).hexdigest()[:12]


# ---------------------------------------------------------------- data split
def tuning_split(base_cfg, n_train, n_val, seed=1, filt=None, min_train=None):
    """(train_ids, val_ids, rows_by_id). Items outside the test sample of base_cfg (and outside its groups), stratified by
    gold. filt replaces the base config's sample filter for the tuning pool (e.g. when the test filter selects every item).
    min_train: accept a training set shorter than n_train down to this size (used for the pool screened for contested items)."""
    spec = base_cfg["benchmark_spec"]
    test_items, _ = S.load_items(base_cfg)
    test_ids = {it["id"] for it in test_items}
    gfield = spec.get("group")
    gkey = lambda r: S.get_path(r.get("meta", {}), gfield) if gfield else None
    rows = [json.loads(l) for l in open(spec["data"]) if l.strip()]
    for r in rows:
        r["id"], r["gold"] = str(r["id"]), str(r["gold"])
    by_id = {r["id"]: r for r in rows}
    test_groups = {gkey(by_id[i]) for i in test_ids if i in by_id} - {None}
    f = (base_cfg["sample"].get("filter") or {}) if filt is None else filt
    for k, v in f.items():
        allowed = v if isinstance(v, list) else [v]
        rows = [r for r in rows if S.get_path(r, k) in allowed]
    pool = [r for r in rows if r["id"] not in test_ids and (gkey(r) is None or gkey(r) not in test_groups)]
    units = {}   # a group (pair) is one unit, so both members land in the same split
    for r in pool:
        units.setdefault(gkey(r) if gkey(r) is not None else ("id", r["id"]), []).append(r)
    units = list(units.values())
    rng = random.Random(seed)
    rng.shuffle(units)
    strata = {}
    for u in units:
        strata.setdefault("|".join(sorted(r["gold"] for r in u)), []).append(u)
    order, keys = [], sorted(strata)
    while any(strata[k] for k in keys):   # round-robin over the gold strata, in the seeded order
        for k in keys:
            if strata[k]:
                order.append(strata[k].pop(0))
    need = n_val + (min_train if min_train is not None else n_train)
    if sum(map(len, order)) < need:
        raise SystemExit(f"tuning pool has {sum(map(len, order))} items outside the test sample, need {need} "
                         f"(train {n_train} + val {n_val}). Lower the sizes or set tuning.filter in the GEPA config.")
    val, train = [], []
    for u in order:   # fill val first; a unit that would overflow val goes to train; stop when train is full
        if len(val) + len(u) <= n_val:
            val.extend(r["id"] for r in u)
        elif len(train) + len(u) <= n_train:
            train.extend(r["id"] for r in u)
        if len(val) >= n_val and len(train) >= n_train:
            break
    if len(val) < n_val or len(train) < (min_train if min_train is not None else n_train):
        raise SystemExit(f"could only fill train {len(train)}/{n_train} and val {len(val)}/{n_val} (groups do not split evenly); "
                         "use even sizes or more tuning items")
    return train, val, by_id


# ---------------------------------------------------------------- judge
def judge_text(judge_lm, component, text, task):
    raw = judge_lm(JUDGE_PROMPT.format(role=COMPONENT_ROLE[component], task=task, text=text))
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
        return float(obj["score"]), str(obj.get("reason", ""))
    except (ValueError, KeyError, TypeError):
        return None, f"unparsable judge reply: {(raw or '')[:200]}"


# ---------------------------------------------------------------- adapter
class PanelAdapter:
    """GEPA adapter: evaluate(batch of item ids, candidate) runs the panel and scores the panel's decision per item."""
    propose_new_texts = None   # GEPA's default proposer (reflection model + REFLECTION_TEMPLATE) writes the new texts

    def __init__(self, base_cfg_path, component, rounds, fixed, seed_texts, engine, rows_by_id, workdir, judge_lm, task,
                 n_agents=5, gate=None, log=print, run_sig="", score_mode="share", val_ids=()):
        """run_sig: a string naming the task model and engine settings; it is part of every cache key, so a work folder reused
        with another model never serves replies or gate decisions from the old one."""
        self.base_cfg_path, self.component, self.rounds = base_cfg_path, component, rounds
        self.fixed, self.seed_texts = fixed, seed_texts
        self.engine, self.rows, self.workdir, self.judge_lm, self.task = engine, rows_by_id, workdir, judge_lm, task
        self.n_agents, self.gate, self.log = n_agents, gate or {"min_score": 4, "max_len_ratio": 3.0}, log
        self.run_sig, self.score_mode, self.val_ids = run_sig, score_mode, set(val_ids)
        self.attempts = []   # rewrites tested in this process: text, minibatch score vs parent, validation score, gate
        self._last = None    # (batch, text, mean) of the last evaluation, to pair a rewrite with its parent
        self.judge_sig = getattr(judge_lm, "model", "") + "|" + str(getattr(judge_lm, "effort", ""))
        base = S.load_experiment(base_cfg_path)
        self.spec = base["benchmark_spec"]
        self.primary = base.get("primary_aggregator") or ("majority" if self.spec.get("positive") else "plurality")
        self.gate_cache = {}
        os.makedirs(workdir, exist_ok=True)
        self.cand_log = os.path.join(workdir, "candidates.jsonl")
        if os.path.exists(self.cand_log):   # resume: reuse gate decisions (judge calls) of earlier runs
            for l in open(self.cand_log):
                r = json.loads(l)
                if r.get("gate") and r.get("gate_hash"):
                    self.gate_cache[r["gate_hash"]] = r["gate"]

    def texts(self, candidate):
        t = dict(self.fixed)
        t[self.component] = candidate[self.component]
        return t

    def panel_cfg(self, texts):
        over = {"rounds": self.rounds, "protocols": ["debate"], "aggregators": [self.primary],
                "orchestrator": {"enabled": False}, "primary_aggregator": self.primary,
                "agents": {"n": self.n_agents, "system": texts["system"], "personas": []},
                "prompts": {"revise_template": texts["revise"] if self.rounds > 0 else None}}
        return S.load_experiment(self.base_cfg_path, over)

    def check_gate(self, text):
        h = text_hash(self.component, text, self.task, self.judge_sig, json.dumps(self.gate, sort_keys=True))
        if h in self.gate_cache:
            return self.gate_cache[h]
        seed = self.seed_texts[self.component]
        g = {"ok": True, "reasons": []}
        if self.component == "revise" and (text.count("{own}") != 1 or text.count("{peers}") != 1):
            g["ok"] = False
            g["reasons"].append("must contain {own} and {peers} exactly once each")
        lim = word_limit(seed, self.gate["max_len_ratio"])
        if len(text.split()) > lim:
            g["ok"] = False
            g["reasons"].append(f"too long ({len(text.split())} words; limit {lim})")
        if not g["ok"] and text != seed:   # already rejected: no judge call
            self.gate_cache[h] = g
            g["gate_hash"] = h
            return g
        score, why = judge_text(self.judge_lm, self.component, text, self.task)
        g["judge"], g["judge_reason"] = score, why
        if text != seed and (score is None or score < self.gate["min_score"]):
            g["ok"] = False
            g["reasons"].append(f"naturalness judge gave {score}: {why}")
        self.gate_cache[h] = g
        g["gate_hash"] = h
        return g

    def evaluate(self, batch, candidate, capture_traces=False, tag="t0"):
        """tag names the draw: runs are keyed f"{item}#{tag}", and sampling seeds follow the key. The contested screen uses its
        own tag, so GEPA's later runs of the seed are fresh draws, not the very draws that made the items contested."""
        from gepa.core.adapter import EvaluationBatch
        texts = self.texts(candidate)
        h = text_hash(texts["system"], texts["revise"], str(self.rounds), str(self.n_agents), self.run_sig,
                      os.path.abspath(self.base_cfg_path))
        gate = self.check_gate(candidate[self.component])
        rec = {"time": time.time(), "component": self.component, "hash": h, "text": candidate[self.component],
               "gate": gate, "gate_hash": gate.get("gate_hash"), "items": list(batch), "run_sig": self.run_sig}
        if not gate["ok"]:
            fb = "The instruction was rejected before testing: " + "; ".join(gate["reasons"])
            outs = [{"id": i, "rejected": True} for i in batch]
            rec.update(scores=[0.0] * len(batch), mean=0.0)
            self._log(rec)
            self._track(batch, candidate[self.component], 0.0, gate)
            return EvaluationBatch(outputs=outs, scores=[0.0] * len(batch),
                                   trajectories=[{"id": i, "rejected": fb} for i in batch] if capture_traces else None)
        cfg = self.panel_cfg(texts)
        app = PanelApp(cfg)
        app.inputs = {i: self.rows[i]["input"] for i in batch}
        uniq = list(dict.fromkeys(batch))   # GEPA pads a short training set with repeats: run each item once
        runs = [Run(f"{i}#{tag}", {"id": i, "gold": self.rows[i]["gold"], "meta": self.rows[i].get("meta", {})}, 0) for i in uniq]
        Runner(app, self.engine, os.path.join(self.workdir, "evals", h), wave=max(1, len(runs)), save_logs=True,
               log=lambda m: None).run(runs)
        outs, scores, trajs = [], [], []
        last = "initial" if self.rounds == 0 else "rev:debate"
        by_run = {r.item["id"]: r for r in runs}
        for r in (by_run[i] for i in batch):
            st = r.state
            per_round = [st["initial"]] + [st["rev:debate"][t] for t in range(2, 2 + self.rounds)] if self.rounds else [st["initial"]]
            final = [per_round[-1].get(a) for a in app.agents]
            dec = decide(self.primary, final, self.spec)
            if self.score_mode == "vote":
                ok = float(dec == r.item["gold"])
            else:   # share of agents right; invalid answers (None) count as wrong
                ok = sum((x or {}).get("label") == r.item["gold"] for x in final) / max(1, len(final))
            outs.append({"id": r.item["id"], "decision": dec, "gold": r.item["gold"]})
            scores.append(ok)
            if capture_traces:
                trajs.append({"id": r.item["id"], "task": app._task(r), "gold": r.item["gold"], "decision": dec,
                              "agents": app.agents, "rounds": per_round})
        rec.update(scores=scores, mean=sum(scores) / max(1, len(scores)), last_phase=last, score_mode=self.score_mode)
        self._log(rec)
        self._track(batch, candidate[self.component], rec["mean"], gate)
        return EvaluationBatch(outputs=outs, scores=scores, trajectories=trajs if capture_traces else None)

    def _log(self, rec):
        with open(self.cand_log, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        g = rec["gate"]
        self.log(f"  [{self.component}] {rec['hash']}: " + ("REJECTED (" + "; ".join(g["reasons"]) + ") " if not g["ok"] else "")
                 + f"score {rec['mean']:.2f} on {len(rec['scores'])} items, judge {g.get('judge')}")

    # ------------------------------------------------------------ history for the mutation prompt
    def _track(self, batch, text, mean, gate):
        seed = self.seed_texts[self.component]
        if self.val_ids and set(batch) == self.val_ids:   # validation run: the rewrite passed its minibatch
            for at in self.attempts:
                if at["text"] == text:
                    at["val"] = mean
            self._last = None
            return
        if self._last and self._last[0] == sorted(batch) and self._last[1] != text and text != seed:
            self.attempts.append({"text": text, "score": mean, "parent_score": self._last[2],
                                  "rejected": None if gate["ok"] else "; ".join(gate["reasons"])})
        else:
            self._last = (sorted(batch), text, mean)

    def attempts_block(self, last=6):
        """Earlier rewrites of this stage and their outcome, for the mutation prompt ('' when there are none)."""
        if not self.attempts:
            return ""
        lines = []
        for k, at in enumerate(self.attempts[-last:], 1):
            if at["rejected"]:
                out = f"rejected before testing ({at['rejected']})"
            elif at["score"] > at["parent_score"]:
                out = (f"better than its parent on its test batch ({at['score']:.2f} vs {at['parent_score']:.2f})"
                       + (f"; validation {at['val']:.2f}" if "val" in at else ""))
            else:
                out = f"no better than its parent on its test batch ({at['score']:.2f} vs {at['parent_score']:.2f}), dropped"
            lines.append(f"{k}. {out}:\n```\n{at['text']}\n```")
        return ("Earlier rewrites in this run and how they did (score = share of correct answers). Do not repeat them; if they "
                "did not help, try a different idea rather than rewording the same advice:\n" + "\n".join(lines) + "\n\n")

    # ------------------------------------------------------------ reflection data
    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        recs = []
        for tr, sc in zip(eval_batch.trajectories or [], eval_batch.scores):
            if tr.get("rejected"):
                recs.append({"Feedback": tr["rejected"]})
                break
            recs.append(self._record(tr, sc))
        recs.sort(key=lambda r: r.get("_score", 1))   # wrong panels first
        for r in recs:
            r.pop("_score", None)
        return {c: recs for c in components_to_update}

    def _record(self, tr, score):
        gold, agents = tr["gold"], tr["agents"]
        task = tr["task"] if len(tr["task"]) <= 3000 else tr["task"][:3000] + " [...]"
        lab = lambda ans: (ans or {}).get("label") or "invalid"
        r0 = tr["rounds"][0]
        if self.component == "system" and len(agents) == 1:
            a = agents[0]
            outs = f"{lab(r0.get(a))}. {(r0.get(a) or {}).get('rationale', '')}"
            fb = f"Correct answer: {gold}. The answer {lab(r0.get(a))} is {'correct' if score else 'wrong'}."
        elif self.component == "system":
            outs = "\n".join(f"Answer {k + 1}: {lab(r0.get(a))}. {(r0.get(a) or {}).get('rationale', '')}" for k, a in enumerate(agents))
            n_ok = sum(lab(r0.get(a)) == gold for a in agents)
            fb = (f"Correct answer: {gold}. {n_ok} of {len(agents)} independent answers with this instruction are correct.")
        else:
            lines = []
            for t, rd in enumerate(tr["rounds"]):
                lines.append(f"Round {t}: " + ", ".join(f"Agent {k + 1} {lab(rd.get(a))}" for k, a in enumerate(agents)))
            sw, right_wrong, wrong_right = [], 0, 0
            for t in range(1, len(tr["rounds"])):
                for k, a in enumerate(agents):
                    x, y = lab(tr["rounds"][t - 1].get(a)), lab(tr["rounds"][t].get(a))
                    if x != y:
                        right_wrong += x == gold and y != gold
                        wrong_right += x != gold and y == gold
                        sw.append(f"Round {t}, Agent {k + 1} changed {x} -> {y}: {(tr['rounds'][t].get(a) or {}).get('rationale', '')}")
            n0 = sum(lab(r0.get(a)) == gold for a in agents)
            nf = sum(lab(tr["rounds"][-1].get(a)) == gold for a in agents)
            outs = "\n".join(lines + (["Changes of answer:"] + sw if sw else ["No agent changed its answer."]))
            fb = (f"Correct answer: {gold}. Correct agents: {n0} of {len(agents)} in round 0, {nf} at the end; the panel's final "
                  f"decision {tr['decision']} is {'correct' if score else 'wrong'}. Changes right->wrong: {right_wrong}, "
                  f"wrong->right: {wrong_right}.")
        key = "Answer" if len(agents) == 1 else ("Independent answers" if self.component == "system" else "Agents' answers")
        return {"Task": task, key: outs, "Feedback": fb, "_score": score}


def screen_contested(adapter, pool_ids, seed_candidate):
    """Run the seed on pool_ids with the adapter's settings (several independent answers per item, score_mode share);
    returns ({id: share right}, contested ids in pool order: 0 < share < 1). The screen's draws are separate (tag "screen"):
    reusing them would score the seed on exactly the lucky / unlucky draws that made each item contested."""
    ev = adapter.evaluate(list(pool_ids), seed_candidate, tag="screen")
    share = dict(zip(pool_ids, ev.scores))
    return share, [i for i in pool_ids if 0 < share[i] < 1]


def reflection_template(component, seed_text, ratio=3.0):
    max_words = word_limit(seed_text, ratio)
    return REFLECTION_TEMPLATE.replace("{role}", COMPONENT_ROLE[component]).replace("{max_words}", str(max_words)).replace(
        "{extra}", REVISE_EXTRA if component == "revise" else "")


def write_panel_config(path, base_cfg_path, texts, single=False, note=""):
    """A panel config (for scripts/run_panel.py / launch_panel.py) = the base config + the given system and revise texts
    (revise None = the base config's own debate prompt).
    single=k (int, True = 1): k independent agents, no revision rounds, no orchestrator (the single-agent test of a prompt)."""
    import yaml
    base = yaml.safe_load(open(base_cfg_path)) or {}
    cfg = copy.deepcopy(base)
    cfg.setdefault("agents", {})["system"] = texts["system"]
    cfg["agents"]["personas"] = []
    if texts.get("revise") is None:   # keep the base config's own debate prompt (revise_intro / own / peers / close)
        cfg.setdefault("prompts", {}).pop("revise_template", None)
    else:
        cfg.setdefault("prompts", {})["revise_template"] = texts["revise"]
    if single:   # single=k: k independent answers per item, no debate (metrics report the mean single-agent accuracy)
        primary = cfg.get("primary_aggregator") or "majority"
        cfg["agents"]["n"], cfg["rounds"], cfg["aggregators"] = int(single), 0, [primary]
        cfg["orchestrator"] = {"enabled": False}
    with open(path, "w") as f:
        f.write(f"# {note}\n# base: {base_cfg_path}\n" if note else "")
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True, width=120)
