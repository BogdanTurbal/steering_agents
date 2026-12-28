"""PanelApp: a multi-agent panel on a labelled benchmark, as an App for the resumable batched Runner (steering_agents/mas.py).

Rounds (Runner t = 1..T, T = 1 + config rounds):
  t = 1   phase "initial": every agent answers the item independently (round 0 of the protocol description).
  t >= 2  phase "rev:<protocol>" for every protocol in the config, each continuing from its own previous round
          (round 1 of every protocol continues from the shared round-0 answers, so round 0 is generated once):
            debate       the agent sees the task, its own earlier answer(s) and the peers' previous-round answers
            independent  the agent sees the task and its own earlier answer(s) only
  orchestrator (optional): phase "orch:<protocol>" after the last round (and "orch:initial" after round 0 if on_initial),
          one extra call that reads the task and the panel's answers and returns the panel's answer.
One Runner run = one item (trial 0). Agent slots are a1..aN; their seeds differ, so with a shared prompt they differ only by
sampling. Inputs are kept out of the run records (self.inputs), only id / gold / meta are written.
"""
import json
import random
import re

from ..mas import App, Call, Run, sys_user
from . import spec as S

LETTERS = "BCDEFGHIJKLMNOPQRSTUVWXYZ"


class PanelApp(App):
    name = "panel"

    def __init__(self, cfg):
        self.cfg, self.spec = cfg, cfg["benchmark_spec"]
        self.T = 1 + int(cfg["rounds"])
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
        self.needs_think = bool(self.think)
        self.fmt = S.answer_instruction(self.spec)
        self.inputs = {}

    # ------------------------------------------------------------ models and sampling per call (Runner hooks)
    def agent_model(self, call):
        """The weights a call runs on: {"seed", "sigma"} for a thicket agent, None = the base model (also orchestrator)."""
        if self.members is None or call.agent == "orchestrator":
            return None
        m = self.members[self.agents.index(call.agent)]
        return {"seed": int(m["seed"]), "sigma": float(m["sigma"])}

    def sampling(self, call):
        """Per-request sampling override (None = the engine default, the model card's thinking-mode setting)."""
        if call.agent == "orchestrator":
            return self.cfg["orchestrator"].get("sampling")
        if self.members is not None and self.decoding == "greedy":
            return {"temperature": 0.0}
        return self.cfg["agents"].get("sampling")

    # ------------------------------------------------------------ runs and phases
    def runs(self, n_items, n_trials, seed=0):
        cfg = dict(self.cfg, sample=dict(self.cfg["sample"], n_items=n_items, seed=seed))
        items, self.inputs = S.load_items(cfg)
        return [Run(f"{it['id']}#t{k}", it, k) for it in items for k in range(n_trials)]

    def phases(self, t):
        orch = self.cfg["orchestrator"]["enabled"]
        if t == 1:
            return ["initial"] + (["orch:initial"] if orch and self.cfg["orchestrator"].get("on_initial") else [])
        ph = [f"rev:{p}" for p in self.cfg["protocols"]]
        if orch and t == self.T:
            ph += [f"orch:{p}" for p in self.cfg["protocols"]]
        return ph

    # ------------------------------------------------------------ prompts
    def _task(self, run):
        return S.render_user(self.spec, self.inputs[run.item["id"]])

    def _show(self, ans):
        """An answer as the agents see it: the configured peer fields as JSON (or a marker if it failed)."""
        if not ans or ans.get("failed"):
            return "(no valid answer)"
        return json.dumps({k: ans[k] for k in self.cfg["peers"]["fields"] if k in ans}, ensure_ascii=False)

    def _peer_order(self, run, t, agent):
        others = [a for a in self.agents if a != agent]
        if self.cfg["peers"]["shuffle"]:   # a fresh order per item, round and agent, so position carries no signal
            random.Random(f"{run.id}|{t}|{agent}").shuffle(others)
        return others

    def _peer_name(self, i, a):
        lab = self.cfg["peers"].get("label")
        if lab:
            return lab.format(i=i + 1, letter=LETTERS[i], n=self.agents.index(a) + 1)   # {n}: the agent's fixed number
        return f"Agent {LETTERS[i]}" if self.cfg["peers"]["anonymous"] else a

    def _line(self, p):
        """One answer as a peer line: 'label. "rationale"' (or a marker if it failed)."""
        p = p or {}
        if p.get("failed") or "label" not in p:
            return "(no valid answer)"
        extra = " ".join(f'"{p[k]}"' if k == "rationale" else f"{k}={p[k]}" for k in self.cfg["peers"]["fields"]
                         if k != "label" and k in p)
        return f"{p['label']}. {extra}".rstrip()

    def _think_text(self, ans):
        t = ((ans or {}).get("_think") or "").strip()
        cap = self.think.get("max_chars") if isinstance(self.think, dict) else None
        if cap and len(t) > cap:
            t = ("[...] " + t[-cap:]) if (self.think.get("keep", "last") == "last") else (t[:cap] + " [...]")
        return t or "(no reasoning)"

    def _peer_lines(self, run, t, agent, prev):
        lines = []
        for i, a in enumerate(self._peer_order(run, t, agent)):
            who = self._peer_name(i, a)
            p = prev.get(a) or {}
            if p.get("failed") or "label" not in p:
                lines.append(f"  {who}: (no valid answer)")
            else:
                extra = " ".join(f'"{p[k]}"' if k == "rationale" else f"{k}={p[k]}" for k in self.cfg["peers"]["fields"]
                                 if k != "label" and k in p)
                lines.append(f"  {who}: {p['label']}. {extra}".rstrip())
                if self.think:
                    lines.append(self.cfg["prompts"]["think_peer"].format(who=who, think=self._think_text(p)))
        return "\n".join(lines)

    def _history(self, run, proto, t):
        """Answers of rounds 1..t-1 of this protocol (round 1 = the shared initial round): list of {agent: answer}."""
        st = run.state
        return [st["initial"]] + [st[f"rev:{proto}"][k] for k in range(2, t)]

    def calls(self, run, t, phase):
        st = run.state
        task = self._task(run)
        if phase == "initial":
            orc = self.cfg["agents"].get("oracle") or {}
            told = set(orc.get("agents") or [])

            mi = self.cfg.get("multi_initial")

            def user(a):   # oracle agents get the gold label as hidden information, round 0 only
                u = f"{task}\n\n{mi['instruction']}\n\n{self._multi_fmt()}" if mi else f"{task}\n\n{self.fmt}"
                return u + "\n\n" + orc["text"].format(gold=run.item["gold"]) if a in told else u
            return [Call(run.id, t, phase, a, sys_user(self.systems[a], user(a)),
                         info={"round": 0, "protocol": None, **({"oracle": True} if a in told else {})})
                    for a in self.agents]
        if phase.startswith("rev:"):
            proto, P = phase[4:], self.cfg["prompts"]
            hist = self._history(run, proto, t)
            cs = []
            mi = self.cfg.get("multi_initial")
            if mi and t == 2 and proto == "debate" and mi.get("reveal") == "grouped":   # round 1, structure revealed
                rank = mi.get("rank_names", ["most likely", "next most probable"])

                def pair(x):
                    xs = (x or {}).get("answers") or []
                    return "; ".join(f"{rank[j] if j < len(rank) else f'answer {j + 1}'}: {self._line(y)}" for j, y in enumerate(xs)) \
                        or "(no valid answer)"
                out = []
                for a in self.agents:
                    lines = [f"  {mi.get('own_label', 'Your answers')}: {pair(hist[-1].get(a))}"]
                    lines += [f"  {self._peer_name(i, b)}: {pair(hist[-1].get(b))}" for i, b in enumerate(self._peer_order(run, t, a))]
                    out.append(Call(run.id, t, phase, a, sys_user(self.systems[a], "\n\n".join(
                        [task, mi["round1_intro"], "\n".join(lines), mi["round1_close"], self.fmt])),
                        info={"round": t - 1, "protocol": proto, "peers": {self._peer_name(i, p): p for i, p in
                                                                          enumerate(self._peer_order(run, t, a))}}))
                return out
            if mi and t == 2 and proto == "debate":   # round 1 after a multi-answer round 0: all N*k candidates, one answer
                cands = [(a, x) for a in self.agents for x in ((hist[-1].get(a) or {}).get("answers") or [])]
                out = []
                for a in self.agents:
                    order = list(cands)
                    if mi.get("shuffle", self.cfg["peers"]["shuffle"]):   # shuffle: hide which candidates came in pairs
                        random.Random(f"{run.id}|{t}|{a}|multi").shuffle(order)
                    lab = mi.get("candidate", "Candidate {i}")
                    block = "\n".join(f"  {lab.format(i=i + 1)}: {self._line(x)}" for i, (_, x) in enumerate(order))
                    out.append(Call(run.id, t, phase, a, sys_user(self.systems[a], "\n\n".join(
                        [task, mi["round1_intro"], block, mi["round1_close"], self.fmt])),
                        info={"round": t - 1, "protocol": proto, "multi_candidates": [[b, x["label"]] for b, x in order]}))
                return out
            if self.transcript and proto == "debate":   # fixed names, all agents, all earlier rounds
                lines = []
                for i, h in enumerate(hist):
                    lines.append(f"Round {i}:")
                    for j, b in enumerate(self.agents):
                        lines.append(f"  Agent {j + 1}: {self._line(h.get(b))}")
                block = P["transcript"].format(n=len(self.agents), transcript="\n".join(lines))
                names = {f"Agent {j + 1}": b for j, b in enumerate(self.agents)}
                return [Call(run.id, t, phase, a, sys_user(self.systems[a], "\n\n".join(
                            [task, P["transcript_intro"], block, P["close"], self.fmt])),
                             info={"round": t - 1, "protocol": proto, "peers": names, "style": "transcript"})
                        for a in self.agents]
            for a in self.agents:
                if self.cfg["history"] == "all" and len(hist) > 1:
                    own_raw = "\n" + "\n".join(f"  round {i}: {self._show(h.get(a))}" for i, h in enumerate(hist))
                    own = P["own_all"].format(own=own_raw.lstrip("\n"))
                else:
                    own_raw = self._show(hist[-1].get(a))
                    own = P["own"].format(own=own_raw)
                if self.think and (not isinstance(self.think, dict) or self.think.get("own", True)):
                    extra = "\n" + P["think_own"].format(think=self._think_text(hist[-1].get(a)))
                    own, own_raw = own + extra, own_raw + extra
                info = {"round": t - 1, "protocol": proto}
                peer_text = self._peer_lines(run, t, a, hist[-1]) if proto == "debate" else None
                if proto == "debate":   # who was shown as which name, in the order shown (for peer-influence analysis)
                    info["peers"] = {self._peer_name(i, p): p for i, p in enumerate(self._peer_order(run, t, a))}
                if P.get("revise_template"):   # one text with {own} and {peers} (used by the GEPA loop, scripts/gepa_panel.py)
                    # {own} = the bare answer (history "all": one line per round); one pass, so an answer that contains
                    # the text "{peers}" is left as is
                    fill = {"{own}": own_raw, "{peers}": peer_text or ""}
                    body = re.sub(r"\{own\}|\{peers\}", lambda m: fill[m.group(0)], P["revise_template"])
                    parts = [task, body.strip(), self.fmt]
                else:
                    parts = [task, P["revise_intro"], own]
                    if proto == "debate":
                        parts.append(P["peers"].format(peers=peer_text))
                    parts += [P["close"], self.fmt]
                cs.append(Call(run.id, t, phase, a, sys_user(self.systems[a], "\n\n".join(parts)), info=info))
            return cs
        if phase.startswith("orch:"):
            src = phase[5:]
            final = st["initial"] if src == "initial" else st[f"rev:{src}"][t]
            O = self.cfg["orchestrator"]
            order = list(self.agents)
            if self.cfg["peers"]["shuffle"] and not self.transcript:   # no fixed position for any agent
                random.Random(f"{run.id}|{t}|{phase}").shuffle(order)
            name = (lambda i: f"Agent {i + 1}") if self.transcript else (lambda i: f"Member {chr(65 + i)}")
            lines = "\n".join(f"  {name(i)}: {self._show(final.get(a))}" for i, a in enumerate(order))
            user = f"{task}\n\n{O['instruction'].format(answers=lines)}\n\n{self.fmt}"
            info = {"round": 0 if src == "initial" else t - 1, "protocol": None if src == "initial" else src,
                    "members": {name(i): a for i, a in enumerate(order)}}
            return [Call(run.id, t, phase, "orchestrator", sys_user(S._includes(O["system"]), user), info=info)]
        raise ValueError(phase)

    def _multi_fmt(self):
        mi = self.cfg["multi_initial"]
        k, k_min = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
        lab = f'"label": "<one of {", ".join(self.spec["labels"])}>"'
        one = "{" + lab + ', "rationale": "<at most 40 words>"}'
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
            for x in items:
                if not isinstance(x, dict):
                    continue
                lab = S._norm_label(x.get("label"), self.spec["labels"])
                rat = x.get("rationale")
                if lab and lab not in seen:
                    seen.add(lab)
                    ans.append({"label": lab, "rationale": rat.strip() if isinstance(rat, str) else ""})
            k, k_min = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
            if len(ans) < k_min:
                return None
            ans = ans[:k]
            return {"label": ans[0]["label"], "rationale": ans[0]["rationale"], "answers": ans}
        return S.parse_answer(self.spec, text)

    def apply(self, run, t, phase, results):
        st = run.state
        if phase == "initial":
            st["initial"] = results
        elif phase.startswith("rev:"):
            st.setdefault(phase, {})[t] = results
        elif phase.startswith("orch:"):
            st[phase] = results.get("orchestrator")
