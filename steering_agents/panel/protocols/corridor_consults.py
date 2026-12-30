"""Protocol 3: Corridor Consults (`corridor_consults`).

Each agent conducts N - 1 isolated 1-on-1 consults (N rounds for odd N with a bye slot) following a deterministic
round-robin circle 1-factorization. Every consult restarts fresh from Round 0 — an agent sees only the vignette, its
own Round 0 output, and its single current partner's Round 0 output (anonymous "Colleague", preserving rank labels when
k >= 2). In the final round R, each agent votes privately from the vignette, its own Round 0 output, and its own
private consult notes (no peer votes, no global tally).

See docs/communication_protocols.md (Protocol 3).
"""
import copy

from ...mas import Call, sys_user
from .. import spec as S
from .base import Protocol, RoundCtx, max_r0_k
from .helpers import norm_label, parse_label_in, restricted_answer_fmt, safe_json, seeded_rng, short_text, tied_leaders
from .registry import register

_DEFAULT_RANK_NAMES = ("most likely", "next most probable")


def _circle_schedule(slots: list[str]) -> tuple[list[dict[str, str | None]], list[list[list[str]]]]:
    """Round-robin circle 1-factorization for any N >= 2.

    For even N: N - 1 consult rounds, every agent meets every other agent exactly once.
    For odd N: append a None bye slot (M = N + 1), producing N consult rounds where each agent has 1 bye and
    meets every other agent exactly once.
    """
    ring: list[str | None] = list(slots)
    if len(ring) % 2 == 1:
        ring.append(None)
    m = len(ring)
    n_rounds = m - 1
    fixed = ring[0]
    rotating = ring[1:]

    schedule: list[dict[str, str | None]] = []
    pairings: list[list[list[str]]] = []
    for idx in range(n_rounds):
        rot = rotating[-idx:] + rotating[:-idx] if idx else list(rotating)
        order = [fixed, *rot]
        round_map: dict[str, str | None] = {a: None for a in slots}
        round_pairs: list[list[str]] = []
        for i in range(m // 2):
            u, v = order[i], order[m - 1 - i]
            if u is not None and v is not None:
                round_map[u] = v
                round_map[v] = u
                round_pairs.append([u, v])
        schedule.append(round_map)
        pairings.append(round_pairs)
    return schedule, pairings


def _format_r0_rec(rec: dict | None, rank_names: tuple[str, ...] = _DEFAULT_RANK_NAMES) -> str:
    """Format a single agent's normalized Round-0 record, preserving rank labels when k >= 2."""
    if not rec or rec.get("failed") or not rec.get("candidates"):
        return "(no valid initial answer)"
    cs = rec["candidates"]
    if len(cs) == 1:
        c = cs[0]
        rat = (c.get("rationale") or "").strip()
        return f'{c["label"]}. "{rat}"' if rat else f'{c["label"]}.'
    parts = []
    for idx, c in enumerate(cs):
        rname = rank_names[idx] if idx < len(rank_names) else f"answer {idx + 1}"
        rat = (c.get("rationale") or "").strip()
        parts.append(f'{rname}: {c["label"]}. "{rat}"' if rat else f'{rname}: {c["label"]}.')
    return "; ".join(parts)


def _format_r0_view(ctx: RoundCtx, owner: str) -> str:
    """`owner`'s Round-0 record as a consult shows it.

    multi_initial.rank_names replaces the default rank labels. With multi_initial.shuffle the experiment hides which answer
    came first, so the answers are shown in a random order (fixed per run and owner) under neutral names.
    """
    rec, mi = ctx.r0.get(owner), ctx.cfg.get("multi_initial") or {}
    if mi.get("shuffle") and rec and len(rec.get("candidates") or []) > 1:
        cs = list(rec["candidates"])
        seeded_rng(ctx.run_id, "corridor_hidden_rank", owner).shuffle(cs)
        return _format_r0_rec(dict(rec, candidates=cs), tuple(f"answer {i + 1}" for i in range(len(cs))))
    return _format_r0_rec(rec, tuple(mi.get("rank_names") or _DEFAULT_RANK_NAMES))


@register("corridor_consults")
class CorridorConsultsProtocol(Protocol):
    """Private 1-on-1 corridor consults restarting fresh from Round 0, followed by a private final vote."""

    default_orchestrator_policy = "on_tie"

    def _expected_rounds(self, cfg: dict) -> int:
        n = int(cfg["agents"]["n"])
        return n if n % 2 == 0 else n + 1

    def validate(self, cfg: dict) -> None:
        super().validate(cfg)
        n = int(cfg["agents"]["n"])
        if n < 2:
            raise ValueError(f"protocol {self.id}: corridor_consults requires agents.n >= 2, got {n}")
        expected = self._expected_rounds(cfg)
        if "rounds" in self.params and int(self.params["rounds"]) != expected:
            raise ValueError(
                f"protocol {self.id}: corridor_consults with N={n} requires exactly rounds={expected} "
                f"({expected - 1} consult rounds + 1 final vote), got {self.params['rounds']}"
            )

    def n_rounds(self, cfg: dict) -> int:
        return self._expected_rounds(cfg)

    def subphases(self, r: int, cfg: dict) -> list[str]:
        total = self._expected_rounds(cfg)
        if r < total:
            return [f"c{r}"]
        return [""]

    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict:
        n = int(cfg["agents"]["n"])
        agents = [f"a{i + 1}" for i in range(n)]
        slots = list(agents)
        seeded_rng(run_id, "corridor_slots").shuffle(slots)
        schedule, pairings = _circle_schedule(slots)
        return {
            "slots": slots,
            "schedule": schedule,
            "pairings": pairings,
            "n_consult_rounds": len(schedule),
            "notes": {a: [] for a in agents},
        }

    def _consult_fmt(self, spec: dict) -> str:
        labels = spec.get("labels") or []
        lab_spec = f"<{'|'.join(labels)}>" if len(labels) <= 6 else f"<one of {', '.join(labels)}>"
        return (
            'Reply with JSON only: {"partner_best_point": "<at most 35 words>", '
            '"partner_weakest_point": "<at most 35 words>", '
            f'"provisional_label": "{lab_spec}", "changed": true|false}}'
        )

    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]:
        if max_r0_k(ctx.r0) == 0:
            # All Round-0 agents failed (K = 0): skip gracefully and abstain cleanly.
            return []

        t = r + 1
        phase = f"rev:{self.id}" if not subphase else f"rev:{self.id}:{subphase}"
        n_consult = int(ctx.state.get("n_consult_rounds", len(ctx.agents) - 1))
        pair_note = (ctx.cfg.get("multi_initial") or {}).get("pair_note")   # what an agent's several Round-0 answers mean

        if subphase:
            schedule = ctx.state.get("schedule") or []
            if r < 1 or r > len(schedule):
                return []
            round_map = schedule[r - 1]
            consult_fmt = self._consult_fmt(ctx.spec)
            out: list[Call] = []
            for a in ctx.agents:
                partner = round_map.get(a)
                if partner is None:
                    continue
                partner_rec = ctx.r0.get(partner)
                # Skip consult when partner has no valid Round-0 answer (avoids fictional critiques)
                if not partner_rec or partner_rec.get("failed"):
                    continue
                # Critical design invariant: ALWAYS restart fresh from Round 0.
                # No earlier consult notes, no other peers, no vote counts, no peer identity.
                own_txt = _format_r0_view(ctx, a)
                partner_txt = _format_r0_view(ctx, partner)
                body = (
                    f"This is private 1-on-1 consult {r} of {n_consult} with a single colleague. "
                    "Both of you are sharing your original independent Round 0 assessments (no prior consults are shown). "
                    "Critically evaluate your colleague's reasoning against the case facts and record brief private notes."
                )
                if pair_note:
                    body += " " + pair_note
                user = "\n\n".join([
                    ctx.task,
                    body,
                    f"Your initial answer: {own_txt}\nColleague: {partner_txt}",
                    consult_fmt,
                ])
                out.append(Call(
                    ctx.run_id,
                    t,
                    phase,
                    a,
                    sys_user(ctx.base_systems[a], user),
                    info={
                        "round": r,
                        "protocol": self.id,
                        "subphase": subphase,
                        "partner": partner,
                        "model_slot": a,
                    },
                ))
            return out

        # Final round R (primary voting phase ""): own Round 0 + own private consult notes only.
        notes_map = ctx.state.get("notes") or {}
        out = []
        for a in ctx.agents:
            own_txt = _format_r0_view(ctx, a)
            notes = notes_map.get(a) or []
            if notes:
                note_lines = []
                for note in notes:
                    r_idx = note.get("round", "?")
                    best = (note.get("partner_best_point") or "").strip() or "(none)"
                    weak = (note.get("partner_weakest_point") or "").strip() or "(none)"
                    prov = note.get("provisional_label") or "?"
                    ch = note.get("changed")
                    status = "changed" if ch is True else ("kept" if ch is False else "unanchored")
                    note_lines.append(
                        f"  Consult {r_idx}: best point: \"{best}\"; weakest point: \"{weak}\"; "
                        f"your provisional take: {prov} ({status})"
                    )
                notes_block = "Your private consult notes:\n" + "\n".join(note_lines)
            else:
                notes_block = "Your private consult notes:\n  (no consult notes recorded)"
            intro = (
                "You have finished your private 1-on-1 consults. Review the case, your original initial answer, "
                "and your own private notes below, then cast your final independent vote. "
                "Weigh the medical evidence directly rather than counting agreements."
            )
            if pair_note:
                intro += " " + pair_note
            user = "\n\n".join([
                ctx.task,
                intro,
                f"Your initial answer: {own_txt}",
                notes_block,
                ctx.fmt,
            ])
            out.append(Call(
                ctx.run_id,
                t,
                phase,
                a,
                sys_user(ctx.base_systems[a], user),
                info={
                    "round": r,
                    "protocol": self.id,
                    "n_notes": len(notes),
                    "model_slot": a,
                },
            ))
        return out

    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        prefix = f"rev:{self.id}:"
        if call.phase.startswith(prefix):
            obj = safe_json(text)
            if obj is None:
                return None
            labels = ctx.spec.get("labels") or []
            prov = norm_label(obj.get("provisional_label"), labels)
            if prov is None:
                return None
            best_raw = obj.get("partner_best_point")
            weak_raw = obj.get("partner_weakest_point")
            if not isinstance(best_raw, str) or not isinstance(weak_raw, str):
                return None
            best = short_text(best_raw, max_chars=400)
            weak = short_text(weak_raw, max_chars=400)
            if not best or not weak:
                return None
            changed_raw = obj.get("changed")
            self_reported = None
            if isinstance(changed_raw, bool):
                self_reported = changed_raw
            elif isinstance(changed_raw, str) and changed_raw.strip().lower() in ("true", "false"):
                self_reported = changed_raw.strip().lower() == "true"
            own_lab = (ctx.r0.get(call.agent) or {}).get("label")
            derived_changed = None if own_lab is None else (prov != own_lab)
            return {
                "partner_best_point": best,
                "partner_weakest_point": weak,
                "provisional_label": prov,
                "changed": derived_changed,
                "self_reported_changed": self_reported,
            }
        return S.parse_answer(ctx.spec, text)

    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict:
        new_state = copy.deepcopy(state)
        if not subphase:
            return new_state
        schedule = new_state.get("schedule") or []
        round_map = schedule[r - 1] if 1 <= r <= len(schedule) else {}
        notes_map = new_state.setdefault("notes", {a: [] for a in ctx.agents})
        for a in sorted(results):
            res = results.get(a)
            if not res or res.get("failed"):
                continue
            prov = res.get("provisional_label")
            if prov is None:
                continue
            own_lab = (ctx.r0.get(a) or {}).get("label")
            derived_changed = None if own_lab is None else (prov != own_lab)
            self_rep = res.get("self_reported_changed") if "self_reported_changed" in res else res.get("changed")
            entry = {
                "round": r,
                "partner": round_map.get(a),
                "partner_best_point": res.get("partner_best_point", ""),
                "partner_weakest_point": res.get("partner_weakest_point", ""),
                "provisional_label": prov,
                "changed": derived_changed,
                "self_reported_changed": self_rep,
            }
            agent_notes = [n for n in notes_map.get(a, []) if n.get("round") != r]
            agent_notes.append(entry)
            agent_notes.sort(key=lambda n: int(n.get("round", 0)))
            notes_map[a] = agent_notes
        return new_state

    def readout_fmt(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None:
        tied = tied_leaders(history, self.n_rounds(ctx.cfg))
        if len(tied) > 1:
            return restricted_answer_fmt(ctx.spec, tied)
        return None

    def parse_orchestrator(self, call: Call, text: str, ctx: RoundCtx) -> dict | None:
        tied = tied_leaders(ctx.history, self.n_rounds(ctx.cfg))
        if len(tied) > 1:
            return parse_label_in(text, ctx.spec, allowed=tied)
        return parse_label_in(text, ctx.spec)

    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int:
        if r < n_agents:
            return 220 + 180 * max(1, k_r0)
        return 300 + 140 * max(1, k_r0) + max(0, n_agents - 1) * 140
