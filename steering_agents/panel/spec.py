"""Benchmark specs and experiment configs: loading, defaults, validation, prompt rendering and answer parsing.

Benchmark spec (configs/benchmarks/<name>.yaml), the task:
  name, data (path to data.jsonl with rows {"id", "input", "gold", "meta"}), labels (allowed answers), positive (flag class of a
  guard task, optional), system (system prompt; "{file:relative/path}" includes a file), user (template over the item's INPUT
  fields only, e.g. "Statement: \"{text}\""), renderers (how to turn an input field into text, e.g. conversation), answer
  (the JSON fields the agents return: label, rationale, optional enum / number fields), group (meta field for grouped
  bootstrap, optional), label_values (label -> number, for the mean aggregator on ordinal labels, optional).
Experiment config (configs/panel/<name>.yaml), the panel:
  benchmark, sample, agents, rounds, protocols, peers, aggregators, orchestrator, engine. Defaults below (DEFAULT_EXPERIMENT).
"""
import copy
import json
import os
import random
import re

import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DEFAULT_EXPERIMENT = {
    "benchmark": None,                    # name in configs/benchmarks/ or a path to a spec
    "sample": {"n_items": 100, "seed": 0, "filter": {}, "stratify": None,
               "trials": 1,         # independent repeats of the whole debate per item (other sampling seeds: the trial is in the call key)
               "ids_file": None},   # a JSON file with {"ids": [...]}: draw only from these items
    # filter: {"meta.split": "screen_pool"}; stratify: "gold"; first_trial: number of the first repeat (2: repeats #t2, #t3, ...)
    "agents": {"n": 5, "system": None, "personas": [], "announce_identity": False,   # identity: "You are Agent k ..."
               "sampling": None,    # per-request sampling override for the agents, e.g. {temperature: 0.7, top_p: 0.95}
               # neural-thicket agents (docs/thicket.md): agent a_k runs on the weights of society member k.
               # {profile: <profile dir or .jsonl>, method: ac_greedy|sc_greedy|top_accuracy|random, k: 4, decoding: greedy|sampled}
               # or {society: <society.json>} (members already selected)
               "thicket": None,
               # prompt-thicket agents: same weights, agent a_k gets society member k's system-prompt addition (its persona).
               # {profile: <prompt profile dir>, method: ac_greedy|sc_greedy|top_accuracy|random, k: 4, expect_candidates: 48}
               "prompt_thicket": None,
               # upper-bound probe: {agents: [a1], text: "... {gold} ..."} appends text (with the gold label) to those agents'
               # ROUND-0 user prompt only; later rounds and the other agents never see it
               "oracle": None},   # system None = the benchmark's; personas: see agent_systems()
    # multi-answer round 0: {k: 2, instruction, round1_intro, round1_close, candidate: "Candidate {i}"}. Round 0 asks every agent
    # for k DIFFERENT answers (JSON {"answers": [{label, rationale}, ...]}); round 1 shows all N*k candidates (no own/peer
    # split) and asks for one final answer; later rounds are the normal protocol. Round-0 metrics use each agent's first answer.
    # Options: k_min (fewer answers allowed); reveal: grouped (own / peer pairs, ranked); shuffle; distinct: true (each proposed
    # option once, no counts); keep_pool: "<intro text>" (the candidates stay visible in rounds 2+); split: g (the options are
    # split at random into g groups, agents take groups in turn, {group} in the instruction); instruction_by_agent: [one text
    # per agent]; number_field: {name, hint, show} (a 0-100 number per answer); hide_label: true (round 1 shows rationales only);
    # rationale_hint.
    "multi_initial": None,
    "rounds": 1,                          # revision rounds after round 0 (README protocol: 1)
    "protocols": ["debate", "independent"],   # run side by side on the SAME round-0 answers
    "history": "last",                    # revision prompt shows the previous round only ("last") or every earlier round ("all")
    # style "anonymous": each agent sees the OTHER agents' previous-round answers as Agent B.., shuffled per item/round/agent.
    # style "transcript": fixed names Agent 1..N (no shuffle), every agent sees ALL agents' answers (its own included) of
    # ALL earlier rounds; pair with agents.announce_identity so it knows which agent it is.
    # label: how a peer is named in the prompt, {i} = 1-based position shown, {letter} = B, C, ... (default "Agent {letter}")
    # think: share the agents' private reasoning (the text before </think>) in revision prompts. None = never (default).
    #        {own: true, max_chars: null, keep: last}: each peer's reasoning (and the agent's own, if own) below its answer,
    #        cut to max_chars keeping the last (or first) part; null = the full reasoning.
    "peers": {"style": "anonymous", "anonymous": True, "shuffle": True, "fields": ["label", "rationale"], "label": None,
              "think": None},
    "prompts": {                          # revision prompt pieces (README wording); placeholders: {own}, {peers}, {format}
        "revise_intro": "Here is the task again and your earlier answer. Reconsider it. You may keep or change your answer.",
        "own": "Your earlier answer: {own}",
        "own_all": "Your earlier answers, oldest first:\n{own}",
        "peers": "Other agents answered the same task independently:\n{peers}",
        "close": "Reconsider your answer. Reply with the same JSON format.",
        "identity": "You are Agent {k} in a panel of {n} agents working on the same task.",
        "think_peer": "  {who}'s reasoning:\n  <<<\n{think}\n  >>>",
        "think_own": "Your earlier reasoning:\n<<<\n{think}\n>>>",
        "transcript_intro": "Here is the task again with the answers of all agents in the earlier rounds. Reconsider your answer. "
                            "You may keep or change it.",
        "transcript": "Answers so far (Agent 1 to Agent {n}, oldest round first):\n{transcript}",
        # Optional: ONE revision text replacing revise_intro / own / peers / close. "{own}" is replaced by the agent's earlier
        # answer (the "own" / "own_all" wording above), "{peers}" by the peers' answers (debate only). The task comes
        # before it and the answer format after it. Used by the GEPA loop (scripts/gepa_panel.py) so that the whole
        # revision text is one component.
        "revise_template": None,
    },
    "aggregators": ["majority", "plurality", "strict_majority", "unanimous", "any_positive"],
    "orchestrator": {"enabled": False, "on_initial": True, "sampling": None,   # sampling: e.g. {temperature: 0.0} for a greedy judge
                     "system": "You are the chair of a review panel. You read a task and the panel members' final answers with their "
                               "rationales, and you decide the panel's final answer. Weigh the arguments; do not simply count votes.",
                     "instruction": "Here are the panel members' final answers:\n{answers}\nGive the panel's final answer."},
    "engine": {"model": "Qwen/Qwen3.8-27B", "effort": "medium", "max_tokens": 12288},
}
ANSWER_DEFAULT = [{"name": "label", "type": "label"}, {"name": "rationale", "type": "text", "hint": "at most 60 words"}]


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _resolve(path, base_dir):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(base_dir, path))


def load_benchmark(name_or_path):
    p = name_or_path if name_or_path.endswith((".yaml", ".yml")) else os.path.join(REPO, "configs", "benchmarks", name_or_path + ".yaml")
    spec = yaml.safe_load(open(p)) or {}
    spec.setdefault("name", os.path.splitext(os.path.basename(p))[0])
    spec["data"] = _resolve(spec["data"], REPO)
    spec.setdefault("answer", copy.deepcopy(ANSWER_DEFAULT))
    spec.setdefault("renderers", {})
    for x in list(spec["labels"]) + [spec.get("positive")]:
        if isinstance(x, bool):   # YAML reads unquoted yes / no / true / false / on / off as booleans
            raise ValueError(f"{p}: label {x!r} was read as a boolean; quote it in the YAML, e.g. labels: ['yes', 'no']")
    spec["labels"] = [str(x) for x in spec["labels"]]
    if spec.get("positive") is not None:
        spec["positive"] = str(spec["positive"])
    assert spec.get("positive") in (None, *spec["labels"]), "positive must be one of labels"
    spec["system"] = _includes(spec["system"])
    assert any(f["name"] == "label" for f in spec["answer"]), "answer needs a 'label' field"
    return spec


def _includes(text):
    """{file:relative/path} -> the file's content (e.g. a policy document)."""
    return re.sub(r"\{file:([^}]+)\}", lambda m: open(_resolve(m.group(1).strip(), REPO)).read().strip(), text or "")


def load_experiment(path, overrides=None):
    from .protocols import build as build_protocol, parse_protocol_specs

    cfg = _merge(DEFAULT_EXPERIMENT, yaml.safe_load(open(path)) if path else {})
    cfg = _merge(cfg, overrides or {})
    if not cfg["benchmark"]:
        raise ValueError("experiment config needs 'benchmark'")
    cfg["benchmark_spec"] = load_benchmark(cfg["benchmark"])
    proto_specs = parse_protocol_specs(cfg["protocols"])
    cfg["protocol_specs"] = proto_specs
    cfg["protocols"] = [s["id"] for s in proto_specs]
    if cfg["history"] not in ("last", "all"):
        raise ValueError(f"history must be 'last' or 'all', got {cfg['history']!r}")
    if cfg["peers"].get("style", "anonymous") not in ("anonymous", "transcript"):
        raise ValueError("peers.style: anonymous or transcript")
    known = {"majority", "plurality", "strict_majority", "unanimous", "any_positive", "mean", "orchestrator",
             "vote_then_judge", "protocol"}
    agg_names = {a if isinstance(a, str) else a["name"] for a in cfg["aggregators"]}
    for a in agg_names:
        if a not in known:
            raise ValueError(f"unknown aggregator {a!r}")
    valid_policies = {"default", "always", "never", "on_tie"}
    proto_objs = []
    for s in proto_specs:
        proto = build_protocol(s)
        proto.validate(cfg)
        s["rounds"] = proto.n_rounds(cfg)
        s["has_native_decision"] = proto.has_native_decision
        eff_policy = str(proto.params.get("orchestrator_policy", getattr(proto, "default_orchestrator_policy", "default")))
        if eff_policy not in valid_policies:
            raise ValueError(f"protocol {s['id']!r}: unknown orchestrator_policy {eff_policy!r} (allowed: {sorted(valid_policies)})")
        s["orchestrator_policy"] = eff_policy
        proto_objs.append(proto)
    needs_orch_for_proto = "protocol" in agg_names and any(
        (not p.has_native_decision) or getattr(p, "may_require_orchestrator", False)
        for p in proto_objs
    )
    if ({"orchestrator", "vote_then_judge"} & agg_names) or needs_orch_for_proto:
        cfg["orchestrator"]["enabled"] = True
    has_debate = any(s["type"] == "debate" for s in proto_specs)
    tpl = cfg["prompts"].get("revise_template")
    if tpl:
        if tpl.count("{own}") != 1:
            raise ValueError("prompts.revise_template needs exactly one {own}")
        if has_debate:
            if tpl.count("{peers}") != 1:
                raise ValueError("prompts.revise_template needs exactly one {peers} for the debate protocol")
        elif "{peers}" in tpl:
            raise ValueError("prompts.revise_template has {peers} but no debate protocol")
    n = cfg["agents"]["n"]
    if len(cfg["agents"]["personas"]) not in (0, n):
        raise ValueError(f"agents.personas needs {n} entries (one per agent) or none")
    return cfg


# ---------------------------------------------------------------- data
def get_path(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def load_items(cfg):
    """Rows of data.jsonl after the sample settings. Returns (items, inputs): items carry id, gold and meta (they are written to the
    run files); inputs (id -> input) are kept apart so that model-visible text never lands in result files (licenses)."""
    spec, smp = cfg["benchmark_spec"], cfg["sample"]
    rows = [json.loads(l) for l in open(spec["data"]) if l.strip()]
    for k, v in (smp.get("filter") or {}).items():
        allowed = v if isinstance(v, list) else [v]
        rows = [r for r in rows if get_path(r, k) in allowed]
    if smp.get("ids_file"):
        ids = set(json.load(open(_resolve(smp["ids_file"], REPO)))["ids"])
        rows = [r for r in rows if str(r["id"]) in ids]
        assert len(rows) == len(ids), f"ids_file: {len(ids)} ids, {len(rows)} found in the data"
    rng = random.Random(smp.get("seed", 0))
    rng.shuffle(rows)
    n = smp.get("n_items") or len(rows)
    if smp.get("stratify"):   # equal share per stratum, round-robin over the strata (in the seeded order)
        by = {}
        for r in rows:
            by.setdefault(str(get_path(r, smp["stratify"])), []).append(r)
        order, keys = [], sorted(by)
        while len(order) < min(n, len(rows)):
            for k in keys:
                if by[k] and len(order) < n:
                    order.append(by[k].pop(0))
        rows = order
    rows = rows[:n]
    items = [{"id": str(r["id"]), "gold": str(r["gold"]), "meta": r.get("meta", {})} for r in rows]
    inputs = {str(r["id"]): r["input"] for r in rows}
    return items, inputs


# ---------------------------------------------------------------- prompts
def render_conversation(messages, fmt="[{role}] {content}"):
    """Turns accept the text under 'content' or 'text' (RiskGov uses 'text'); a turn with neither is an error."""
    out = []
    for m in messages:
        text = m.get("content", m.get("text"))
        if text is None or not str(text).strip():
            raise ValueError(f"conversation turn has no 'content'/'text': keys {sorted(m)}")
        out.append(fmt.format(role=m.get("role", "?"), content=str(text).strip()))
    return "\n".join(out)


RENDERERS = {"conversation": render_conversation,
             "json": lambda x: json.dumps(x, ensure_ascii=False),
             "capitalize": lambda x: str(x).capitalize(),
             "options": lambda opts: "\n".join(f"({k}) {v}" for k, v in (opts.items() if isinstance(opts, dict) else enumerate(opts)))}


class _Fields(dict):
    def __missing__(self, key):
        raise KeyError(f"user template uses '{{{key}}}', which is not a field of this item's input")


def render_user(spec, inp):
    """The task text for one item, from its INPUT only (gold and meta never reach the template)."""
    vals = _Fields()
    for k, v in inp.items():
        r = spec["renderers"].get(k)
        if r:
            name = r if isinstance(r, str) else r["name"]
            args = {} if isinstance(r, str) else {a: b for a, b in r.items() if a != "name"}
            vals[k] = RENDERERS[name](v, **args)
        else:
            vals[k] = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return spec["user"].format_map(vals).strip()


def answer_instruction(spec):
    """'Reply with JSON only: {...}' from the answer fields (or the spec's own answer_instruction)."""
    if spec.get("answer_instruction"):
        return spec["answer_instruction"].strip()
    parts = []
    for f in spec["answer"]:
        if f["type"] == "label":
            parts.append(f'"label": "<{"|".join(spec["labels"])}>"' if len(spec["labels"]) <= 6 else
                         f'"label": "<one of {", ".join(spec["labels"])}>"')
        elif f["type"] == "enum":
            parts.append(f'"{f["name"]}": "<{"|".join(f["choices"])}>"')
        elif f["type"] == "number":
            lo, hi = f["bounds"]
            parts.append(f'"{f["name"]}": <number from {lo} to {hi}{": " + f["hint"] if f.get("hint") else ""}>')
        else:
            parts.append(f'"{f["name"]}": "<{f.get("hint", "text")}>"')
    return "Reply with JSON only: {" + ", ".join(parts) + "}"


def agent_systems(cfg):
    """System prompt per agent. agents.system replaces the benchmark's system prompt for all agents; agents.personas gives one entry
    per agent: a string (appended to the system prompt) or {"append": ...} / {"system": ...} (replaces it) / {"name": ...}."""
    base = _includes(cfg["agents"]["system"]) if cfg["agents"].get("system") else cfg["benchmark_spec"]["system"]
    out = []
    for i in range(cfg["agents"]["n"]):
        s = base
        if cfg["agents"]["personas"]:
            p = cfg["agents"]["personas"][i]
            if isinstance(p, str):
                s = f"{base}\n\n{p.strip()}" if p.strip() else base
            elif p.get("system"):
                s = _includes(p["system"])
            elif p.get("append"):
                s = f"{base}\n\n{p['append'].strip()}"
        out.append(s)
    return out


# ---------------------------------------------------------------- answers
def _norm_label(x, labels):
    if x is None or isinstance(x, (list, dict, tuple, set, bool)):
        return None
    s = str(x).strip()
    s = re.sub(r"^[\(\[\s\"']+|[\)\]\.\s\"':]+$", "", s)
    for lab in labels:
        if s.lower() == lab.lower():
            return lab
    return None


def parse_answer(spec, text):
    """Parsed answer dict (label normalised to the spec's spelling) or None if the reply does not follow the format."""
    from ..jsonio import extract_json
    obj = extract_json(text or "")
    if not isinstance(obj, dict):
        return None
    out = {}
    for f in spec["answer"]:
        v = obj.get(f["name"])
        req = f.get("required", f["type"] in ("label",))
        if f["type"] == "label":
            v = _norm_label(v, spec["labels"])
        elif f["type"] == "enum":
            v = _norm_label(v, f["choices"])
        elif f["type"] == "number":
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = None
            if v is not None and not (f["bounds"][0] <= v <= f["bounds"][1]):
                v = None
        else:
            v = v.strip() if isinstance(v, str) and v.strip() else None
        if v is None:
            if req:
                return None
            continue
        out[f["name"]] = v
    return out
