"""Orchestrator-driven MAS (paper Alg. 1) executed as batched, resumable phases.

An App defines runs (item x trial [x condition]), per-round phases (e.g. worker `review`, then orchestrator `orch`),
the chat calls of each phase, how to parse an agent's reply, and how the parsed replies update the run state.
The Runner submits every call of a phase across a wave of runs to vLLM at once, appends each reply to records.jsonl as
soon as it finishes, re-samples unparsable replies with new seeds and resumes by replaying stored parsed replies through
App.apply.
"""
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .llm import seed_for


@dataclass
class Call:
    run: str
    t: int
    phase: str
    agent: str
    messages: list
    info: dict | None = None   # app-specific context saved with the record (e.g. which peer was shown as which letter)
    @property
    def key(self):
        return f"{self.run}|{self.t}|{self.phase}|{self.agent}"


@dataclass
class Run:
    id: str
    item: dict
    trial: int
    cond: str = "base"
    state: dict = field(default_factory=dict)
    @property
    def meta(self):
        m = {k: v for k, v in self.item.items() if k not in ("text", "stub", "jd", "resume")}
        return {"run": self.id, "trial": self.trial, "cond": self.cond, **m}


class App(ABC):
    name: str
    T: int = 5
    scale: tuple = (1, 5)

    @abstractmethod
    def runs(self, n_items, n_trials, seed): ...
    @abstractmethod
    def phases(self, t): ...
    @abstractmethod
    def calls(self, run, t, phase): ...
    @abstractmethod
    def parse(self, call, text): ...        # dict or None
    @abstractmethod
    def apply(self, run, t, phase, results): ...   # results: agent -> parsed dict (or {"failed": True})
    def probe_spec(self, call):
        """{field: K} of the numbers whose token distribution is read after the reply (confidence.py), or None."""
        return None


def sys_user(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


CONTROL_CONDS = ("nopeer", "rep")   # extra runs for the confidence study; the paper's metrics use only the other conditions


def control_runs(app, n_items, seed=0, nopeer_frac=0.0, rep_frac=0.0, rep_trials=1, main_trials=1):
    """Extra runs on a prefix of the (seeded, shuffled) items, for the confidence study (notes/confidence_plan.md):
    - cond "nopeer": the base condition, but from round 2 on every worker sees only its own earlier replies (no peers, no
      orchestrator messages). Separates conformity from spontaneous score drift.
    - cond "rep": trials main_trials..rep_trials-1 of the base condition (trials below main_trials are the main run), for
      run-to-run variability.
    App.runs takes a prefix of the same shuffled list, so these items are the first ones of the main run."""
    out = []
    n_np = max(1, round(nopeer_frac * n_items)) if nopeer_frac > 0 else 0
    for r in app.runs(n_np, 1, seed) if n_np else []:
        if r.cond == "base":
            out.append(Run(r.id.removesuffix("#base") + "#nopeer", r.item, r.trial, "nopeer"))
    n_rep = max(1, round(rep_frac * n_items)) if rep_frac > 0 and rep_trials > main_trials else 0
    for r in app.runs(n_rep, rep_trials, seed) if n_rep else []:
        if r.cond == "base" and r.trial >= main_trials:
            out.append(Run(r.id.removesuffix("#base") + ("#rep" if r.id.endswith("#base") else ""), r.item, r.trial, "rep"))
    return out


def _repair_jsonl_tail(path):
    """Ensure an existing JSONL file ends cleanly on a valid JSON record + newline before appending.

    If a previous job was killed mid-write leaving a torn trailing line, truncate back to the last complete valid
    newline so newly appended records are never concatenated onto a corrupt fragment.
    """
    if not os.path.exists(path):
        return
    with open(path, "rb+") as f:
        data = f.read()
        if not data:
            return
        if data.endswith(b"\n"):
            # Check whether the final line before the newline is valid JSON
            idx = data.rfind(b"\n", 0, len(data) - 1)
            last = data[idx + 1:-1]
            try:
                json.loads(last.decode("utf-8"))
                return
            except Exception:
                f.seek(idx + 1 if idx >= 0 else 0)
                f.truncate()
                return
        # File does not end with a newline: either a valid unterminated JSON line or a torn fragment
        idx = data.rfind(b"\n")
        last = data[idx + 1:]
        try:
            json.loads(last.decode("utf-8"))
            f.seek(0, os.SEEK_END)
            f.write(b"\n")
        except Exception:
            f.seek(idx + 1 if idx >= 0 else 0)
            f.truncate()


class Runner:
    def __init__(self, app, engine, out_dir, shard=(0, 1), wave=192, retries=2, log=print, save_logs=False, on_round=None):
        self.on_round = on_round   # called as on_round(t) after every round of a wave (e.g. to refresh the metrics)
        self.app, self.eng, self.out, self.shard = app, engine, out_dir, shard
        self.wave, self.retries, self.log, self.save_logs = wave, retries, log, save_logs
        os.makedirs(out_dir, exist_ok=True)
        self.rec_path = os.path.join(out_dir, f"records_shard{shard[0]}of{shard[1]}.jsonl")
        _repair_jsonl_tail(self.rec_path)
        self.done = {}
        if os.path.exists(self.rec_path):
            for ln in open(self.rec_path):
                if not ln.strip():
                    continue
                try:
                    r = json.loads(ln)
                except json.JSONDecodeError:   # skip malformed interior line
                    continue
                self.done[r["key"]] = r

    def _generate(self, calls):
        """Apps whose agents are different MODELS (neural-thicket agents: app.agent_model(call) -> spec) cannot share a
        batch: the calls are grouped by model, the engine switches weights (engine.set_agent), then each group runs.
        Groups run in a fixed order (base model last)."""
        if getattr(self.app, "agent_model", None) is None:
            return self._generate_batch(calls)
        groups = {}
        for c in calls:
            spec = self.app.agent_model(c)
            groups.setdefault(json.dumps(spec, sort_keys=True), (spec, []))[1].append(c)
        for key in sorted(groups, key=lambda k: k == "null"):   # agents in the order they appear (a1, a2, ...), base model last
            spec, cs = groups[key]
            if not any(c.key not in self.done for c in cs):
                continue
            self.eng.set_agent(spec)
            if spec:
                self.log(f"  agent model {spec}: {len(cs)} calls")
            self._generate_batch(cs)

    def _generate_batch(self, calls):
        """Fill self.done for calls. Every reply is appended (and flushed) to records.jsonl the moment it finishes, so an
        interrupted job loses only the calls that were still generating. Unparsable replies are re-sampled in a new pass."""
        pending = {c.key: c for c in calls if c.key not in self.done}
        attempts = {k: 0 for k in pending}
        tot_toks = {k: 0 for k in pending}
        tot_think = {k: 0 for k in pending}
        discarded = {k: [] for k in pending}   # unparsable replies that were re-sampled (kept with save_logs)
        while pending:
            keys = list(pending)
            nxt, n, ntok, t0 = {}, 0, 0, time.time()
            batch = [(pending[k].messages, seed_for(k, attempts[k])) for k in keys]
            probes = [self.app.probe_spec(pending[k]) for k in keys]
            sampling = [self.app.sampling(pending[k]) for k in keys] if hasattr(self.app, "sampling") else None
            kw = {"sampling": sampling} if sampling and any(sampling) else {}
            with open(self.rec_path, "a", buffering=1) as f:
                for i, o in self.eng.stream(batch, probes if any(probes) else None, **kw):
                    k, c = keys[i], pending[keys[i]]
                    try:
                        parsed = self.app.parse(c, o.answer) if o.answer else None
                    except (ValueError, TypeError, RecursionError, KeyError, AttributeError, OverflowError):
                        parsed = None
                    attempts[k] += 1
                    tot_toks[k] += o.n_tokens
                    tot_think[k] += o.think_tokens
                    n, ntok = n + 1, ntok + o.n_tokens
                    if parsed is None and attempts[k] <= self.retries and o.finish != "prompt_too_long":
                        nxt[k] = c
                        if self.save_logs:
                            discarded[k].append({"seed": seed_for(k, attempts[k] - 1), "answer": o.answer, "think": o.think,
                                                 "finish": o.finish, "n_tokens": o.n_tokens, "think_tokens": o.think_tokens})
                    else:
                        rec = {"key": k, "run": c.run, "t": c.t, "phase": c.phase, "agent": c.agent,
                               "parsed": parsed if parsed is not None else {"failed": True},
                               "answer": o.answer, "think_tokens": o.think_tokens, "n_tokens": o.n_tokens,
                               "total_think_tokens": tot_think[k], "total_n_tokens": tot_toks[k],
                               "finish": o.finish, "attempts": attempts[k], "seed": seed_for(k, attempts[k] - 1),
                               "time": round(time.time(), 1)}
                        if c.info:
                            rec["info"] = c.info
                        if getattr(self.app, "agent_model", None) is not None:   # which weights produced it (thicket)
                            rec["agent_model"] = self.app.agent_model(c)
                        if self.save_logs:   # full log: the exact prompt, the private reasoning, and the discarded attempts
                            rec["messages"], rec["think"] = c.messages, o.think
                            if discarded[k]:
                                rec["discarded"] = discarded[k]
                        if o.conf is not None:
                            rec["conf"] = o.conf
                        self.done[k] = rec
                        f.write(json.dumps(rec) + "\n")
                    if n % 200 == 0:
                        dt = time.time() - t0
                        self.log(f"  {n}/{len(keys)} calls, {ntok / dt:.0f} gen tok/s, retry-queue {len(nxt)}")
            self.log(f"  pass done: {n} calls, {ntok} gen tok, {time.time() - t0:.0f}s, retry-queue {len(nxt)}")
            pending = nxt

    def _result(self, key):
        """The parsed answer handed to app.apply. Apps that show agents' reasoning to each other (needs_think) also get the
        private reasoning, as "_think" (from the record: saved with save_logs, which they require)."""
        rec = self.done[key]
        if getattr(self.app, "needs_think", False) and not rec["parsed"].get("failed"):
            return {**rec["parsed"], "_think": rec.get("think", "")}
        return rec["parsed"]

    def run(self, runs):
        assert len({r.id for r in runs}) == len(runs), "duplicate run ids"
        runs = sorted(runs, key=lambda r: r.id)[self.shard[0]::self.shard[1]]
        with open(os.path.join(self.out, f"runs_shard{self.shard[0]}of{self.shard[1]}.jsonl"), "w") as f:
            for r in runs:
                f.write(json.dumps(r.meta) + "\n")
        for w in range(0, len(runs), self.wave):
            wave = runs[w:w + self.wave]
            self.log(f"wave {w // self.wave + 1}/{-(-len(runs) // self.wave)}: {len(wave)} runs")
            for t in range(1, self.app.T + 1):
                for phase in self.app.phases(t):
                    per_run = {r.id: self.app.calls(r, t, phase) for r in wave}
                    self.log(f" round {t} phase {phase}: {sum(map(len, per_run.values()))} calls")
                    self._generate([c for cs in per_run.values() for c in cs])
                    for r in wave:
                        self.app.apply(r, t, phase, {c.agent: self._result(c.key) for c in per_run[r.id]})
                        if hasattr(self.app, "synthetic_records"):
                            extras = self.app.synthetic_records(r, t, phase) or []
                            if extras:
                                to_write = []
                                for rec in extras:
                                    prev = self.done.get(rec["key"])
                                    if prev is None:
                                        self.done[rec["key"]] = rec
                                        to_write.append(rec)
                                    elif prev.get("parsed") != rec.get("parsed"):
                                        raise RuntimeError(
                                            f"non-deterministic replay for {rec['key']}: "
                                            f"cached {prev.get('parsed')!r} != recomputed {rec.get('parsed')!r}"
                                        )
                                if to_write:
                                    with open(self.rec_path, "a", buffering=1) as f:
                                        for rec in to_write:
                                            f.write(json.dumps(rec) + "\n")
                if self.on_round:
                    self.on_round(t)
