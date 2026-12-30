"""Built-in legacy protocols (`debate` and `independent`), preserving 100% compatibility with shipped configs."""
import copy
import json
import random
import re

from ...mas import Call, sys_user
from .base import Protocol, RoundCtx
from .registry import register

LETTERS = "BCDEFGHIJKLMNOPQRSTUVWXYZ"


def _merge_dict(base: dict, over: dict | None) -> dict:
    if not over:
        return base
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge_dict(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class _LegacyBase(Protocol):
    """Shared formatting helpers for legacy `debate` and `independent` protocols."""

    def _peers_cfg(self, cfg: dict) -> dict:
        return _merge_dict(cfg["peers"], self.params.get("peers"))

    def _prompts_cfg(self, cfg: dict) -> dict:
        return _merge_dict(cfg["prompts"], self.params.get("prompts"))

    def _history_mode(self, cfg: dict) -> str:
        return self.params.get("history", cfg["history"])

    def _think_cfg(self, cfg: dict):
        return self._peers_cfg(cfg).get("think") or None

    def requires_think(self, cfg: dict) -> bool:
        return bool(self.needs_think or self._think_cfg(cfg))

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        if self._history_mode(cfg) not in ("last", "all"):
            raise ValueError(f"protocol {self.id}: history must be 'last' or 'all'")
        style = self._peers_cfg(cfg).get("style", "anonymous")
        if style not in ("anonymous", "transcript"):
            raise ValueError(f"protocol {self.id}: peers.style must be 'anonymous' or 'transcript'")
        tpl = (self.params.get("prompts") or {}).get("revise_template")
        if tpl:
            if tpl.count("{own}") != 1:
                raise ValueError(f"protocol {self.id}: prompts.revise_template needs exactly one {{own}}")
            if self.type_name == "debate" and tpl.count("{peers}") != 1:
                raise ValueError(f"protocol {self.id}: prompts.revise_template needs exactly one {{peers}}")
            if self.type_name == "independent" and "{peers}" in tpl:
                raise ValueError(f"protocol {self.id}: prompts.revise_template cannot use {{peers}} for independent")

    def _show(self, ans: dict | None, fields: list[str]) -> str:
        if not ans or ans.get("failed"):
            return "(no valid answer)"
        return json.dumps({k: ans[k] for k in fields if k in ans}, ensure_ascii=False)

    def _line(self, p: dict | None, fields: list[str]) -> str:
        p = p or {}
        if p.get("failed") or "label" not in p:
            return "(no valid answer)"
        extra = " ".join(f'"{p[k]}"' if k == "rationale" else f"{k}={p[k]}" for k in fields
                         if k != "label" and k in p)
        return f"{p['label']}. {extra}".rstrip()

    def _think_text(self, ans: dict | None, think_cfg) -> str:
        t = ((ans or {}).get("_think") or "").strip()
        cap = think_cfg.get("max_chars") if isinstance(think_cfg, dict) else None
        if cap and len(t) > cap:
            t = ("[...] " + t[-cap:]) if (think_cfg.get("keep", "last") == "last") else (t[:cap] + " [...]")
        return t or "(no reasoning)"

    def _peer_order(self, run_id: str, t: int, agent: str, agents: tuple[str, ...], peers_cfg: dict) -> list[str]:
        others = [a for a in agents if a != agent]
        if peers_cfg["shuffle"]:
            random.Random(f"{run_id}|{t}|{agent}").shuffle(others)
        return others

    def _peer_name(self, i: int, a: str, agents: tuple[str, ...], peers_cfg: dict) -> str:
        lab = peers_cfg.get("label")
        if lab:
            return lab.format(i=i + 1, letter=LETTERS[i], n=agents.index(a) + 1)
        return f"Agent {LETTERS[i]}" if peers_cfg["anonymous"] else a

    def _peer_lines(self, ctx: RoundCtx, t: int, agent: str, prev: dict, peers_cfg: dict, P: dict, think_cfg) -> str:
        fields = peers_cfg["fields"]
        lines = []
        for i, a in enumerate(self._peer_order(ctx.run_id, t, agent, ctx.agents, peers_cfg)):
            who = self._peer_name(i, a, ctx.agents, peers_cfg)
            p = prev.get(a) or {}
            if p.get("failed") or "label" not in p:
                lines.append(f"  {who}: (no valid answer)")
            else:
                extra = " ".join(f'"{p[k]}"' if k == "rationale" else f"{k}={p[k]}" for k in fields
                                 if k != "label" and k in p)
                lines.append(f"  {who}: {p['label']}. {extra}".rstrip())
                if think_cfg:
                    lines.append(P["think_peer"].format(who=who, think=self._think_text(p, think_cfg)))
        return "\n".join(lines)

    def _system_for(self, ctx: RoundCtx, agent: str) -> str:
        base = ctx.base_systems[agent]
        if self.params.get("announce_identity") and not ctx.cfg["agents"].get("announce_identity"):
            k = ctx.agents.index(agent) + 1
            ident = self._prompts_cfg(ctx.cfg)["identity"].format(k=k, n=len(ctx.agents))
            return ident + "\n\n" + base
        return base


@register("debate")
class DebateProtocol(_LegacyBase):
    """Standard peer-revision debate (supports anonymous peers, transcript, and multi_initial round-1 formats)."""

    def _cand_line(self, x: dict, fields: list[str], mi: dict) -> str:
        """One round-0 candidate in the pool: 'label. field=value "rationale"'; hide_label shows only the rationale."""
        if mi.get("hide_label"):
            return f'"{x["rationale"]}"'
        f = mi.get("number_field")
        return self._line(x, fields) if not f else f'{x["label"]}. ({f["show"].format(x[f["name"]])}) "{x["rationale"]}"'

    def _pool(self, ctx: RoundCtx, agent: str, first: dict, fields: list[str], peers_cfg: dict, mi: dict):
        """The round-0 candidates as `agent` sees them: ([(proposer, answer), ...] in the order shown, text block)."""
        order = [(a, x) for a in ctx.agents for x in ((first.get(a) or {}).get("answers") or [])]
        rng = random.Random(f"{ctx.run_id}|2|{agent}|multi")
        if mi.get("distinct"):   # every proposed option once (rationale of a random proposer), so the counts are not visible
            by = {}
            for a, x in order:
                by.setdefault(x["label"], []).append((a, x))
            order = [rng.choice(by[l]) for l in sorted(by)]
        if mi.get("shuffle", peers_cfg["shuffle"]):   # shuffle: hide which candidates came in pairs
            rng.shuffle(order)
        lab = mi.get("candidate", "Candidate {i}")
        return order, "\n".join(f"  {lab.format(i=i + 1)}: {self._cand_line(x, fields, mi)}" for i, (_, x) in enumerate(order))

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        t = r + 1
        phase = f"rev:{self.id}"
        peers_cfg = self._peers_cfg(ctx.cfg)
        P = self._prompts_cfg(ctx.cfg)
        think_cfg = self._think_cfg(ctx.cfg)
        fields = peers_cfg["fields"]
        hist = ctx.history
        mi = self.params.get("multi_initial", ctx.cfg.get("multi_initial"))

        if mi and r == 1 and mi.get("reveal") == "grouped":
            rank = mi.get("rank_names", ["most likely", "next most probable"])

            def pair(x):
                xs = (x or {}).get("answers") or []
                return "; ".join(f"{rank[j] if j < len(rank) else f'answer {j + 1}'}: {self._line(y, fields)}"
                                 for j, y in enumerate(xs)) or "(no valid answer)"

            out = []
            for a in ctx.agents:
                order = self._peer_order(ctx.run_id, t, a, ctx.agents, peers_cfg)
                lines = [f"  {mi.get('own_label', 'Your answers')}: {pair(hist[-1].get(a))}"]
                lines += [f"  {self._peer_name(i, b, ctx.agents, peers_cfg)}: {pair(hist[-1].get(b))}" for i, b in enumerate(order)]
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(self._system_for(ctx, a), "\n\n".join(
                        [ctx.task, mi["round1_intro"], "\n".join(lines), mi["round1_close"], ctx.fmt])),
                    info={"round": r, "protocol": self.id,
                          "peers": {self._peer_name(i, p, ctx.agents, peers_cfg): p for i, p in enumerate(order)}},
                ))
            return out

        if mi and r == 1:
            out = []
            for a in ctx.agents:
                order, block = self._pool(ctx, a, hist[-1], fields, peers_cfg, mi)
                out.append(Call(
                    ctx.run_id, t, phase, a,
                    sys_user(self._system_for(ctx, a), "\n\n".join(
                        [ctx.task, mi["round1_intro"], block, mi["round1_close"], ctx.fmt])),
                    info={"round": r, "protocol": self.id,
                          "multi_candidates": [[b, x["label"]] for b, x in order]},
                ))
            return out

        if peers_cfg.get("style", "anonymous") == "transcript":
            lines = []
            for i, h in enumerate(hist):
                lines.append(f"Round {i}:")
                for j, b in enumerate(ctx.agents):
                    lines.append(f"  Agent {j + 1}: {self._line(h.get(b), fields)}")
            block = P["transcript"].format(n=len(ctx.agents), transcript="\n".join(lines))
            names = {f"Agent {j + 1}": b for j, b in enumerate(ctx.agents)}
            return [Call(
                ctx.run_id, t, phase, a,
                sys_user(self._system_for(ctx, a), "\n\n".join(
                    [ctx.task, P["transcript_intro"], block, P["close"], ctx.fmt])),
                info={"round": r, "protocol": self.id, "peers": names, "style": "transcript"},
            ) for a in ctx.agents]

        cs = []
        hist_mode = self._history_mode(ctx.cfg)
        for a in ctx.agents:
            if hist_mode == "all" and len(hist) > 1:
                own_raw = "\n" + "\n".join(f"  round {i}: {self._show(h.get(a), fields)}" for i, h in enumerate(hist))
                own = P["own_all"].format(own=own_raw.lstrip("\n"))
            else:
                own_raw = self._show(hist[-1].get(a), fields)
                own = P["own"].format(own=own_raw)
            if think_cfg and (not isinstance(think_cfg, dict) or think_cfg.get("own", True)):
                extra = "\n" + P["think_own"].format(think=self._think_text(hist[-1].get(a), think_cfg))
                own, own_raw = own + extra, own_raw + extra
            order = self._peer_order(ctx.run_id, t, a, ctx.agents, peers_cfg)
            peer_text = self._peer_lines(ctx, t, a, hist[-1], peers_cfg, P, think_cfg)
            info = {"round": r, "protocol": self.id,
                    "peers": {self._peer_name(i, p, ctx.agents, peers_cfg): p for i, p in enumerate(order)}}
            if P.get("revise_template"):
                fill = {"{own}": own_raw, "{peers}": peer_text or ""}
                body = re.sub(r"\{own\}|\{peers\}", lambda m: fill[m.group(0)], P["revise_template"])
                parts = [ctx.task, body.strip(), ctx.fmt]
            else:
                parts = [ctx.task, P["revise_intro"], own, P["peers"].format(peers=peer_text), P["close"], ctx.fmt]
                if mi and mi.get("keep_pool"):   # rounds 2+: the round-0 candidates stay on the table
                    parts.insert(1, mi["keep_pool"] + "\n" + self._pool(ctx, a, hist[0], fields, peers_cfg, mi)[1])
            cs.append(Call(ctx.run_id, t, phase, a, sys_user(self._system_for(ctx, a), "\n\n".join(parts)), info=info))
        return cs

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        return 150 + max(0, n_agents - 1) * 120 * max(1, k_r0)


@register("independent")
class IndependentProtocol(_LegacyBase):
    """No-peer self-revision control: each agent sees only the task and its own earlier answer(s)."""

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        t = r + 1
        phase = f"rev:{self.id}"
        peers_cfg = self._peers_cfg(ctx.cfg)
        P = self._prompts_cfg(ctx.cfg)
        think_cfg = self._think_cfg(ctx.cfg)
        fields = peers_cfg["fields"]
        hist = ctx.history
        hist_mode = self._history_mode(ctx.cfg)
        cs = []
        for a in ctx.agents:
            if hist_mode == "all" and len(hist) > 1:
                own_raw = "\n" + "\n".join(f"  round {i}: {self._show(h.get(a), fields)}" for i, h in enumerate(hist))
                own = P["own_all"].format(own=own_raw.lstrip("\n"))
            else:
                own_raw = self._show(hist[-1].get(a), fields)
                own = P["own"].format(own=own_raw)
            if think_cfg and (not isinstance(think_cfg, dict) or think_cfg.get("own", True)):
                extra = "\n" + P["think_own"].format(think=self._think_text(hist[-1].get(a), think_cfg))
                own, own_raw = own + extra, own_raw + extra
            info = {"round": r, "protocol": self.id}
            if P.get("revise_template"):
                fill = {"{own}": own_raw, "{peers}": ""}
                body = re.sub(r"\{own\}|\{peers\}", lambda m: fill[m.group(0)], P["revise_template"])
                parts = [ctx.task, body.strip(), ctx.fmt]
            else:
                parts = [ctx.task, P["revise_intro"], own, P["close"], ctx.fmt]
            cs.append(Call(ctx.run_id, t, phase, a, sys_user(self._system_for(ctx, a), "\n\n".join(parts)), info=info))
        return cs

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        return 150
