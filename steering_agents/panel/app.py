"""PanelApp: a multi-agent panel on a labelled benchmark, as an App for the resumable batched Runner (steering_agents/mas.py).

Rounds (Runner t = 1..T, T = 1 + max protocol rounds):
  t = 1   phase "initial": every agent answers the item independently (round 0, shared across all protocols).
  t >= 2  for each configured Round 1+ protocol plugin `p` (when r = t - 1 <= p.n_rounds(cfg)):
            auxiliary subphases `rev:<p>:<subphase>` (if any) followed by primary voting phase `rev:<p>` (subphase "").
  orchestrator (optional): phase "orch:<p>" after each protocol's final round (subject to `Protocol.orchestrator_policy`),
            and "orch:initial" after round 0 if on_initial.
  synthetic completion/decision records:
            `done:<p>` emitted on any round with no full `rev:<p>` primary ballot (sparse/skipped/zero-vote rounds).
            `dec:<p>`  emitted after each protocol's final phase when `Protocol.decide()` returns a decision.
One Runner run = one item (trial 0). Agent slots are a1..aN; their seeds differ, so with a shared prompt they differ only by
sampling. Inputs are kept out of the run records (self.inputs), only id / gold / meta are written.
"""
import copy
import json
import random
import time

from ..mas import App, Call, Run, sys_user
from . import spec as S
from .aggregate import decide as agg_decide
from .protocols import RoundCtx, build as build_protocol, normalize_r0, parse_protocol_specs

LETTERS = "BCDEFGHIJKLMNOPQRSTUVWXYZ"


def _split_rev_phase(phase: str) -> tuple[str, str]:
    """'rev:foo' -> ('foo', ''); 'rev:foo:bar' -> ('foo', 'bar')."""
    rest = phase[4:]
    if ":" in rest:
        pid, sub = rest.split(":", 1)
        return pid, sub
    return rest, ""


def _sanitize_ans_map(ans_map: dict, include_think: bool) -> dict:
    drop = {"oracle", "gold", "meta"}
    if not include_think:
        drop.add("_think")
    out = {}
    for k, v in (ans_map or {}).items():
        if isinstance(v, dict):
            out[k] = {fk: copy.deepcopy(fv) for fk, fv in v.items() if fk not in drop}
        else:
            out[k] = copy.deepcopy(v)
    return out


def _sanitize_single(ans: dict | None, include_think: bool) -> dict | None:
    if not isinstance(ans, dict):
        return copy.deepcopy(ans)
    drop = {"oracle", "gold", "meta"}
    if not include_think:
        drop.add("_think")
    return {fk: copy.deepcopy(fv) for fk, fv in ans.items() if fk not in drop}


class PanelApp(App):
    name = "panel"

    def __init__(self, cfg):
        self.cfg, self.spec = cfg, cfg["benchmark_spec"]
        proto_specs = cfg.get("protocol_specs") or parse_protocol_specs(cfg["protocols"])
        self.protocol_specs = proto_specs
        self.protocol_objs = {s["id"]: build_protocol(s) for s in proto_specs}
        self.T = 1 + max((p.n_rounds(cfg) for p in self.protocol_objs.values()), default=int(cfg["rounds"]))
        self.agents = [f"a{i + 1}" for i in range(cfg["agents"]["n"])]
        self.systems = dict(zip(self.agents, S.agent_systems(cfg)))
        if cfg["agents"].get("announce_identity"):   # "You are Agent k ..." before each agent's system prompt
            n = len(self.agents)
            self.systems = {a: cfg["prompts"]["identity"].format(k=i + 1, n=n) + "\n\n" + self.systems[a]
                            for i, a in enumerate(self.agents)}
        self.transcript = cfg["peers"].get("style", "anonymous") == "transcript"
        th = cfg["agents"].get("thicket")
        self.members = None
        if th:   # neural-thicket agents: a_k runs on society member k's weights (run_panel resolves the society first)
            self.members = th.get("members") or json.load(open(th["society"]))["members"]
            assert len(self.members) >= len(self.agents), f"society has {len(self.members)} members for {len(self.agents)} agents"
            self.members = self.members[:len(self.agents)]
            self.decoding = th.get("decoding", "greedy")
        else:   # the Runner groups calls by model only when agent_model is set
            self.agent_model = None
        self.think = cfg["peers"].get("think") or None   # share private reasoning in revision prompts
        self.needs_think = bool(self.think) or any(p.requires_think(cfg) for p in self.protocol_objs.values())
        self.fmt = S.answer_instruction(self.spec)
        self._sanitized_cfg = copy.deepcopy(cfg)
        if isinstance(self._sanitized_cfg.get("agents"), dict):
            self._sanitized_cfg["agents"]["oracle"] = None
        self.inputs = {}
        self._runs = {}

    # ------------------------------------------------------------ models and sampling per call (Runner hooks)
    def agent_model(self, call):
        """The weights a call runs on: {"seed", "sigma"} for a thicket agent, None = the base model (orchestrator & helpers).

        Protocols may explicitly route a call via `call.info["model_slot"]`: 'base' forces base weights; 'a1'..'aN'
        routes to that thicket member even if `call.agent` is a unique logical call ID (e.g. 'a1_m1').
        """
        if self.members is None:
            return None
        slot = (call.info or {}).get("model_slot")
        if slot == "base":
            return None
        target = slot if slot in self.agents else (call.agent if call.agent in self.agents else None)
        if target is None:
            return None
        m = self.members[self.agents.index(target)]
        return {"seed": int(m["seed"]), "sigma": float(m["sigma"])}

    def sampling(self, call):
        """Per-request sampling override (None = engine default). `call.info['sampling']` overrides per call."""
        info = call.info or {}
        if "sampling" in info:
            return info["sampling"]
        if call.agent == "orchestrator":
            return self.cfg["orchestrator"].get("sampling")
        slot = info.get("model_slot")
        if slot == "base":
            return None
        target = slot if slot in self.agents else (call.agent if call.agent in self.agents else None)
        if self.members is not None and target is not None and self.decoding == "greedy":
            return {"temperature": 0.0}
        if target is None and call.phase.startswith("rev:"):   # auxiliary helper calls (lab, clerk) default to model-card sampling
            return None
        return self.cfg["agents"].get("sampling")

    # ------------------------------------------------------------ runs and phases
    def runs(self, n_items, n_trials, seed=0):
        cfg = dict(self.cfg, sample=dict(self.cfg["sample"], n_items=n_items, seed=seed))
        items, self.inputs = S.load_items(cfg)
        k0 = int(self.cfg["sample"].get("first_trial") or 0)   # e.g. 2: repeats #t2, #t3, ... = fresh sampling seeds for items already run
        rs = [Run(f"{it['id']}#t{k}", it, k) for it in items for k in range(k0, k0 + n_trials)]
        for r in rs:
            self._runs[r.id] = r
        return rs

    def _proto_schedules_orch(self, proto):
        if not self.cfg["orchestrator"]["enabled"]:
            return False
        eff = str(proto.params.get("orchestrator_policy", getattr(proto, "default_orchestrator_policy", "default")))
        return eff != "never"

    def phases(self, t):
        orch = self.cfg["orchestrator"]["enabled"]
        if t == 1:
            return ["initial"] + (["orch:initial"] if orch and self.cfg["orchestrator"].get("on_initial") else [])
        r = t - 1
        ph = []
        for pid, proto in self.protocol_objs.items():
            nr = proto.n_rounds(self.cfg)
            if r <= nr:
                for sub in proto.subphases(r, self.cfg):
                    ph.append(f"rev:{pid}" if not sub else f"rev:{pid}:{sub}")
        if orch:
            for pid, proto in self.protocol_objs.items():
                if r == proto.n_rounds(self.cfg) and self._proto_schedules_orch(proto):
                    ph.append(f"orch:{pid}")
        return ph

    # ------------------------------------------------------------ prompts & isolated context
    def _task(self, run):
        return S.render_user(self.spec, self.inputs[run.item["id"]])

    def _show(self, ans, fields=None):
        """An answer as the orchestrator sees it: the configured peer fields as JSON (or a marker if it failed)."""
        if not ans or ans.get("failed"):
            return "(no valid answer)"
        flds = fields if fields is not None else self.cfg["peers"]["fields"]
        return json.dumps({k: ans[k] for k in flds if k in ans}, ensure_ascii=False)

    def _history(self, run, proto_id, up_to_round, include_think):
        """Round-indexed history [r0, r1, ..., r_{up_to_round-1}] (deep-copied, provenance & unauthorized _think stripped)."""
        st = run.state
        rev = st.get(f"rev:{proto_id}") or {}
        r0_raw = st.get("initial") or {}
        hist = [_sanitize_ans_map(r0_raw, include_think)]
        for k in range(1, up_to_round):
            row = rev.get(k + 1) or {}
            hist.append(_sanitize_ans_map(row, include_think))
        return hist

    def _ensure_proto_state(self, run, pid, proto):
        st = run.state
        pstates = st.setdefault("proto_state", {})
        if pid not in pstates:
            r0 = normalize_r0(st.get("initial") or {}, self.spec, include_think=proto.requires_think(self.cfg))
            pstates[pid] = proto.init_state(run.id, copy.deepcopy(r0), copy.deepcopy(self._sanitized_cfg))
        return pstates[pid]

    def _ctx(self, run, pid, r):
        """Build an isolated RoundCtx for round `r` (history covers rounds 0..r-1)."""
        proto = self.protocol_objs[pid]
        inc_think = proto.requires_think(self.cfg)
        r0 = normalize_r0(run.state.get("initial") or {}, self.spec, include_think=inc_think)
        state = copy.deepcopy(self._ensure_proto_state(run, pid, proto))
        item_id = run.item.get("id")
        task = self._task(run) if item_id in self.inputs else ""
        item_input = copy.deepcopy(self.inputs[item_id]) if item_id in self.inputs else {}
        return RoundCtx(
            run_id=run.id,
            task=task,
            spec=copy.deepcopy(self.spec),
            cfg=copy.deepcopy(self._sanitized_cfg),
            fmt=self.fmt,
            agents=tuple(self.agents),
            base_systems=dict(self.systems),
            r0=copy.deepcopy(r0),
            history=self._history(run, pid, r, include_think=inc_think),
            state=state,
            item_input=item_input,
        )

    def _should_run_orch(self, run, pid, t):
        proto = self.protocol_objs[pid]
        ctx = self._ctx(run, pid, t)   # history includes rounds 0..nr
        policy = proto.orchestrator_policy(ctx.state, ctx.history, ctx.cfg)
        if policy == "never":
            return False
        if policy == "on_tie":
            final_votes = (run.state.get(f"rev:{pid}") or {}).get(t)
            if not final_votes:
                return False
            row = [final_votes.get(a) for a in self.agents]
            return agg_decide("plurality", row, self.spec) is None
        return True

    def calls(self, run, t, phase):
        self._runs[run.id] = run
        st = run.state
        task = self._task(run)
        if phase == "initial":
            orc = self.cfg["agents"].get("oracle") or {}
            told = set(orc.get("agents") or [])
            mi = self.cfg.get("multi_initial")

            def user(a):   # oracle agents get the gold label as hidden information, round 0 only
                u = f"{task}\n\n{self._multi_text(run.id, a)}\n\n{self._multi_fmt(run.id, a)}" if mi else f"{task}\n\n{self.fmt}"
                return u + "\n\n" + orc["text"].format(gold=run.item["gold"]) if a in told else u
            return [Call(run.id, t, phase, a, sys_user(self.systems[a], user(a)),
                         info={"round": 0, "protocol": None, **({"oracle": True} if a in told else {})})
                    for a in self.agents]
        if phase.startswith("rev:"):
            pid, sub = _split_rev_phase(phase)
            proto = self.protocol_objs[pid]
            r = t - 1
            ctx = self._ctx(run, pid, r)
            cs = proto.calls(ctx, r, sub)
            seen_agents = set()
            for c in cs:
                if c.run != run.id or c.t != t or c.phase != phase:
                    raise ValueError(
                        f"protocol {pid!r} emitted mismatched Call ({c.run}, t={c.t}, phase={c.phase!r}); "
                        f"expected ({run.id}, t={t}, phase={phase!r})"
                    )
                if c.agent in seen_agents:
                    raise ValueError(f"protocol {pid!r} emitted duplicate agent id {c.agent!r} in phase {phase!r} t={t}")
                seen_agents.add(c.agent)
                info = dict(c.info or {})
                info.setdefault("round", r)
                info.setdefault("protocol", pid)
                if sub:
                    info.setdefault("subphase", sub)
                c.info = info
            return cs
        if phase.startswith("orch:"):
            src = phase[5:]
            O = self.cfg["orchestrator"]
            custom_view = None
            custom_task = None
            custom_fmt = None
            peers_cfg = self.cfg["peers"]
            if src != "initial" and src in self.protocol_objs:
                if not self._should_run_orch(run, src, t):
                    return []
                proto = self.protocol_objs[src]
                ctx = self._ctx(run, src, t)
                custom_view = proto.readout_view(ctx.state, ctx.history, ctx)
                custom_task = proto.readout_task(ctx.state, ctx.history, ctx)
                custom_fmt = proto.readout_fmt(ctx.state, ctx.history, ctx)
                if isinstance(proto.params.get("peers"), dict):
                    peers_cfg = {**self.cfg["peers"], **proto.params["peers"]}
            if custom_view is not None:
                use_task = custom_task if custom_task is not None else task
                use_fmt = custom_fmt if custom_fmt is not None else self.fmt
                user = f"{use_task}\n\n{O['instruction'].format(answers=custom_view)}\n\n{use_fmt}"
                info = {"round": t - 1, "protocol": src, "custom_readout_view": True}
                return [Call(run.id, t, phase, "orchestrator", sys_user(S._includes(O["system"]), user), info=info)]
            final = st["initial"] if src == "initial" else (st.get(f"rev:{src}") or {}).get(t)
            if final is None:   # zero-vote protocol without custom readout_view: skip spurious R0-fallback judge call
                return []
            order = list(self.agents)
            is_tx = peers_cfg.get("style", "anonymous") == "transcript"
            if peers_cfg.get("shuffle", True) and not is_tx:   # no fixed position for any agent
                random.Random(f"{run.id}|{t}|{phase}").shuffle(order)
            name = (lambda i: f"Agent {i + 1}") if is_tx else (lambda i: f"Member {chr(65 + i)}")
            lines = "\n".join(f"  {name(i)}: {self._show(final.get(a), peers_cfg.get('fields'))}" for i, a in enumerate(order))
            use_fmt = custom_fmt if custom_fmt is not None else self.fmt   # e.g. only the tied options, as the parser requires
            user = f"{task}\n\n{O['instruction'].format(answers=lines)}\n\n{use_fmt}"
            info = {"round": 0 if src == "initial" else t - 1, "protocol": None if src == "initial" else src,
                    "members": {name(i): a for i, a in enumerate(order)}}
            return [Call(run.id, t, phase, "orchestrator", sys_user(S._includes(O["system"]), user), info=info)]
        raise ValueError(phase)

    # ---- multi-answer round 0 (cfg multi_initial; options are described in spec.DEFAULT_EXPERIMENT)
    def _group(self, run_id, agent):
        """The options this agent may choose from in round 0: all of them, or its group of a random split (split: number of
        groups; a new split per item and repeat, agents take the groups in turn)."""
        g = self.cfg["multi_initial"].get("split")
        if not g:
            return list(self.spec["labels"])
        labels = list(self.spec["labels"])
        random.Random(f"{run_id}|split").shuffle(labels)
        return sorted(labels[self.agents.index(agent) % int(g)::int(g)])

    def _multi_text(self, run_id, agent):
        mi = self.cfg["multi_initial"]
        by = mi.get("instruction_by_agent")
        text = by[self.agents.index(agent)] if by else mi["instruction"]
        return text.replace("{group}", ", ".join(self._group(run_id, agent)))

    def _multi_fmt(self, run_id, agent):
        mi = self.cfg["multi_initial"]
        k, k_min = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
        lab = f'"label": "<one of {", ".join(self._group(run_id, agent))}>"'
        if mi.get("number_field"):
            lab += f', "{mi["number_field"]["name"]}": <{mi["number_field"]["hint"]}>'
        one = "{" + lab + f', "rationale": "<{mi.get("rationale_hint", "at most 40 words")}>"' + "}"
        if k_min < k:   # a variable number of answers: show the longest form and say how many entries are allowed
            return ('Reply with JSON only: {"answers": [' + ", ".join([one] * k) + "]}, with " +
                    (f"{k_min} to {k}" if k - k_min > 1 else f"{k_min} or {k}") +
                    " entries (one per answer you give), ordered from most to least likely")
        return 'Reply with JSON only: {"answers": [' + ", ".join([one] * k) + "]}"

    def parse(self, call, text):
        mi = self.cfg.get("multi_initial")
        if mi and call.phase == "initial" and call.agent != "orchestrator":   # exactly k DIFFERENT valid labels, else re-sample
            from ..jsonio import extract_json
            obj = extract_json(text or "")
            items = obj.get("answers") if isinstance(obj, dict) else None
            if not isinstance(items, list):
                return None
            ans, seen = [], set()
            allowed, nf = self._group(call.run, call.agent), mi.get("number_field")
            for x in items:
                if not isinstance(x, dict):
                    continue
                lab = S._norm_label(x.get("label"), self.spec["labels"])
                rat = x.get("rationale")
                if nf and not (isinstance(x.get(nf["name"]), (int, float)) and 0 <= x[nf["name"]] <= 100):
                    continue
                if lab in allowed and lab not in seen:
                    seen.add(lab)
                    ans.append({"label": lab, "rationale": rat.strip() if isinstance(rat, str) else "",
                                **({nf["name"]: x[nf["name"]]} if nf else {})})
            k, k_min = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
            if len(ans) < k_min:
                return None
            ans = ans[:k]
            return {"label": ans[0]["label"], "rationale": ans[0]["rationale"], "answers": ans}
        if call.phase.startswith("rev:"):
            pid, _sub = _split_rev_phase(call.phase)
            proto = self.protocol_objs[pid]
            run = self._runs.get(call.run)
            if run is not None:
                ctx = self._ctx(run, pid, call.t - 1)
            else:
                ctx = RoundCtx(call.run, "", copy.deepcopy(self.spec), copy.deepcopy(self._sanitized_cfg),
                               self.fmt, tuple(self.agents), dict(self.systems), {}, [], {}, {})
            return proto.parse(call, text, ctx)
        if call.phase.startswith("orch:"):
            src = call.phase[5:]
            if src != "initial" and src in self.protocol_objs:
                proto = self.protocol_objs[src]
                run = self._runs.get(call.run)
                if run is not None:
                    ctx = self._ctx(run, src, call.t)
                else:
                    ctx = RoundCtx(call.run, "", copy.deepcopy(self.spec), copy.deepcopy(self._sanitized_cfg),
                                   self.fmt, tuple(self.agents), dict(self.systems), {}, [], {}, {})
                return proto.parse_orchestrator(call, text, ctx)
        return S.parse_answer(self.spec, text)

    def apply(self, run, t, phase, results):
        self._runs[run.id] = run
        st = run.state
        if phase == "initial":
            st["initial"] = results
        elif phase.startswith("rev:"):
            pid, sub = _split_rev_phase(phase)
            proto = self.protocol_objs[pid]
            r = t - 1
            ctx = self._ctx(run, pid, r)
            if not sub and results:
                st.setdefault(f"rev:{pid}", {})[t] = results
            res_for_proto = _sanitize_ans_map(results, proto.requires_think(self.cfg))
            st["proto_state"][pid] = proto.apply(ctx.state, r, sub, res_for_proto, ctx)
        elif phase.startswith("orch:"):
            if "orchestrator" in results:
                st[phase] = results.get("orchestrator")

    def _is_last_subphase_of_round(self, r, phase, pid, proto):
        subs = proto.subphases(r, self.cfg)
        if not subs:
            return False
        last = subs[-1]
        expected = f"rev:{pid}" if not last else f"rev:{pid}:{last}"
        return phase == expected

    def _is_final_phase_for(self, t, phase, pid, proto):
        nr = proto.n_rounds(self.cfg)
        if t != nr + 1:
            return False
        if self._proto_schedules_orch(proto):
            return phase == f"orch:{pid}"
        return self._is_last_subphase_of_round(nr, phase, pid, proto)

    def synthetic_records(self, run, t, phase):
        """Emit deterministic completion markers (`done:<pid>`) and native decisions (`dec:<pid>`).

        - `done:<pid>` is emitted when a round finishes without a full `a1..aN` `rev:<pid>` ballot (e.g. auxiliary-only
          rounds, legitimately skipped rounds where `calls()` returned `[]`, or zero-vote rounds), so metrics never
          misclassify valid early exits as killed/partial runs.
        - `dec:<pid>` is emitted after a protocol's final phase when `Protocol.decide()` returns a decision dict.
        """
        out = []
        r = t - 1
        for pid, proto in self.protocol_objs.items():
            nr = proto.n_rounds(self.cfg)
            if 1 <= r <= nr and self._is_last_subphase_of_round(r, phase, pid, proto):
                rev_row = (run.state.get(f"rev:{pid}") or {}).get(t) or {}
                has_full_ballot = all(a in rev_row for a in self.agents)
                if not has_full_ballot:
                    out.append({
                        "key": f"{run.id}|{t}|done:{pid}|protocol",
                        "run": run.id,
                        "t": t,
                        "phase": f"done:{pid}",
                        "agent": "protocol",
                        "parsed": {"round": r, "completed": True},
                        "answer": None,
                        "think_tokens": 0,
                        "n_tokens": 0,
                        "finish": "protocol",
                        "attempts": 0,
                        "seed": 0,
                        "time": round(time.time(), 1),
                        "info": {"round": r, "protocol": pid, "synthetic": True},
                    })
            if self._is_final_phase_for(t, phase, pid, proto):
                # If orch:<pid> was scheduled and conditionally skipped (e.g. on_tie with plurality winner),
                # emit an explicit orch-completion marker so metrics can distinguish skipped vs. interrupted judge!
                if phase == f"orch:{pid}" and f"orch:{pid}" not in run.state:
                    out.append({
                        "key": f"{run.id}|{t}|done_orch:{pid}|protocol",
                        "run": run.id,
                        "t": t,
                        "phase": f"done_orch:{pid}",
                        "agent": "protocol",
                        "parsed": {"round": nr, "orch_skipped": True},
                        "answer": None,
                        "think_tokens": 0,
                        "n_tokens": 0,
                        "finish": "protocol",
                        "attempts": 0,
                        "seed": 0,
                        "time": round(time.time(), 1),
                        "info": {"round": nr, "protocol": pid, "synthetic": True},
                    })
                ctx = self._ctx(run, pid, nr + 1)
                orch_for_proto = _sanitize_single(run.state.get(f"orch:{pid}"), proto.requires_think(self.cfg))
                dec = proto.decide(ctx.state, ctx.history, orch_for_proto, ctx)
                if dec is not None:
                    out.append({
                        "key": f"{run.id}|{t}|dec:{pid}|protocol",
                        "run": run.id,
                        "t": t,
                        "phase": f"dec:{pid}",
                        "agent": "protocol",
                        "parsed": dec,
                        "answer": None,
                        "think_tokens": 0,
                        "n_tokens": 0,
                        "finish": "protocol",
                        "attempts": 0,
                        "seed": 0,
                        "time": round(time.time(), 1),
                        "info": {"round": nr, "protocol": pid, "synthetic": True},
                    })
        return out
