"""End-to-end CPU integration tests for all 10 Round 1+ communication protocol plugins.

Runs all 10 protocols side-by-side with `debate` on:
  1. `configs/panel/healthcare_10protocols_ranked_top2.yaml` (Ranked Top-2 Round 0, shared R0, full report + resume)
  2. 1-answer Round 0 including forced `K = 1` unanimous and `K = 0` all-failed edge cases across all 10 protocols.

Run: uv run --offline --with pyyaml --with pandas --with torch python3 tests/protocols_10_test.py
"""
import json
import os
import random
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.llm import Out
from steering_agents.mas import Runner
from steering_agents.panel import metrics as M
from steering_agents.panel import spec as S
from steering_agents.panel.analysis import load_run
from steering_agents.panel.app import PanelApp
from steering_agents.panel.protocols import list_protocols

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from panel_report import report

ALL_10 = [
    "courtroom",
    "blind_lab",
    "corridor_consults",
    "dissent_hearing",
    "mm_conference",
    "ranked_ballot",
    "evidence_board",
    "independent_audit",
    "pairwise_tournament",
    "sealed_appeals",
]


class ProtocolFakeEngine:
    """Deterministic fake engine producing valid structured JSON for every subphase of all 10 protocols."""

    def __init__(self, spec):
        self.spec = spec
        self.labels = list(spec["labels"])

    def _pick_allowed(self, rng, user, fallback=None):
        m = re.search(r'<one of ([A-J,\s]+?)(?: or null)?>', user)
        if m:
            xs = [x.strip() for x in m.group(1).split(",") if x.strip() in self.labels]
            if xs:
                return xs
        return list(fallback or self.labels)

    def _reply(self, messages, seed):
        rng = random.Random(f"pfake|{seed}")
        user = messages[-1]["content"]

        # 1. Ranked multi-answer JSON (`multi_initial` or `ranked_ballot`)
        if '{"answers": [' in user:
            m_slate = re.search(r'<one of ([A-J,\s]+)>', user)
            allowed = [x.strip() for x in m_slate.group(1).split(",") if x.strip() in self.labels] if m_slate else list(self.labels)
            count = user.count('"label":')
            m_cnt = re.search(r'Reply with JSON only: \{"answers": \[(.+?)\]\}', user)
            if m_cnt:
                count = max(1, m_cnt.group(1).count('"label":'))
            k = min(max(1, count), len(allowed))
            picks = rng.sample(allowed, k)
            return json.dumps({"answers": [{"label": lab, "rationale": f"ranked reason for {lab}"} for lab in picks]})

        # 2. Courtroom subphases
        if '"rival_label":' in user:
            allowed = self._pick_allowed(rng, user)
            return json.dumps({"rival_label": rng.choice(allowed), "reason": "strongest competing diagnosis"})
        if '{"briefs":' in user:
            m = re.search(r'"option": "<([A-J,\s|]+)>', user)
            opts = [x.strip() for x in re.split(r"[,|]", m.group(1)) if x.strip() in self.labels] if m else [self.labels[0]]
            return json.dumps({"briefs": [{"option": o, "case": f"Clinical evidence supports {o}."} for o in opts]})
        if '{"attacks":' in user:
            m = re.search(r'"target": "<one of ([A-J,\s]+)>', user)
            opts = [x.strip() for x in m.group(1).split(",") if x.strip() in self.labels] if m else [self.labels[0]]
            return json.dumps({"attacks": [{"target": o, "attack": f"Timeline contradicts {o}."} for o in opts]})
        if '{"closings":' in user:
            m = re.search(r'"option": "<([A-J,\s|]+)>', user)
            opts = [x.strip() for x in re.split(r"[,|]", m.group(1)) if x.strip() in self.labels] if m else [self.labels[0]]
            return json.dumps({"closings": [{"option": o, "rebuttal": f"Labs fit {o}.", "weakest_point": "atypical presentation"} for o in opts]})

        # 3. Blind Lab subphases
        if '{"questions":' in user:
            q1 = f"What is the first-line mechanism of beta-blockers in thyroid storm (seed {seed % 7})?"
            q2 = f"Does normal serum lipase exclude acute pancreatitis after 48 hours (seed {seed % 5})?"
            return json.dumps({"questions": [q1, q2]})
        if '"answer": "<direct factual medical answer' in user:
            return json.dumps({"answer": "Propranolol inhibits peripheral conversion of T4 to T3.", "confidence": "high"})

        # 4. Corridor Consults
        if '"partner_best_point":' in user:
            return json.dumps({
                "partner_best_point": "Highlighted the acute lab abnormality.",
                "partner_weakest_point": "Did not account for contraindication.",
                "provisional_label": rng.choice(self.labels),
                "changed": rng.choice([True, False]),
            })

        # 5. Dissent Hearing subphases
        if '"dissent_label":' in user:
            m_fixed = re.search(r'"dissent_label": "([A-J])"', user)
            if m_fixed:
                d_lab = m_fixed.group(1)
            else:
                d_lab = rng.choice(self._pick_allowed(rng, user))
            return json.dumps({"dissent_label": d_lab, "case": f"Stem clues point to {d_lab}.", "key_claim": "Specific lab value rules out leader."})
        if '"restatement":' in user:
            return json.dumps({"restatement": "The dissent argues a specific lab excludes the leader.", "objection": "That lab can also be normal early."})
        if '"corrections":' in user:
            return json.dumps({"corrections": "Timing is late, not early.", "reply": "Late normal value is decisive."})
        if '"verdict": "REFUTED|CONCEDED"' in user:
            return json.dumps({"verdict": rng.choice(["REFUTED", "CONCEDED"]), "reason": "Checked clinical criteria."})

        # 6. M&M Conference subphases
        if '"missed_clue":' in user:
            m_lead = re.search(r'Suppose.*?\(([A-J])\)', user)
            excl = m_lead.group(1) if m_lead else None
            allowed = self._pick_allowed(rng, user, [l for l in self.labels if l != excl])
            allowed = [l for l in allowed if l != excl] or self.labels
            return json.dumps({"missed_clue": "Elevated potassium.", "failure_story": "Missed electrolyte pattern.", "replacement": rng.choice(allowed)})
        if '"better_grounded_inquest":' in user:
            return json.dumps({"better_grounded_inquest": rng.choice(["leader_flawed", "rival_flawed", "neither"]), "analysis": "Grounded in lab findings."})

        # 7. Evidence Board subphases
        if '"for": {"option":' in user:
            allowed = self._pick_allowed(rng, user)
            opt1 = rng.choice(allowed)
            opt2 = rng.choice([x for x in allowed if x != opt1] or allowed)
            ids = re.findall(r'\[([A-J]-[FA]\d+)\]', user)
            chal = {"target_id": rng.choice(ids), "text": "Does not fit age and timing."} if ids and rng.random() < 0.7 else None
            return json.dumps({
                "for": {"option": opt1, "text": f"Unique stem finding #{seed % 100} supports {opt1}."},
                "against": {"option": opt2, "text": f"Contraindication #{seed % 100} weakens {opt2}."},
                "challenge": chal,
            })
        if '{"additions":' in user:
            return json.dumps({"additions": [], "challenges": []})
        if '{"rulings":' in user:
            ids = re.findall(r'\[([A-J]-[FA]\d+)\]', user)
            return json.dumps({"rulings": [{"target_id": tid, "verdict": rng.choice(["STANDS", "FALLS"]), "reason": "Verified against stem."} for tid in ids]})

        # 8. Independent Audit subphases
        if '"hard_contradictions":' in user:
            m = re.search(r'"option": "([A-J])"', user)
            opt = m.group(1) if m else self.labels[0]
            return json.dumps({
                "option": opt,
                "hard_contradictions": ["age mismatch"] if rng.random() < 0.4 else [],
                "wrong_target_step": False,
                "missing_required_clues": [],
                "fatal_flaw": False,
            })
        if '"specific_supports":' in user:
            m = re.search(r'"option": "([A-J])"', user)
            opt = m.group(1) if m else self.labels[0]
            return json.dumps({
                "option": opt,
                "specific_supports": ["classic triad"],
                "support_score": rng.randint(1, 3),
            })

        # 9. Pairwise Tournament matches
        if '"winner": "<' in user:
            m = re.search(r'"winner": "<([A-J]) or ([A-J])>"', user)
            pair = [m.group(1), m.group(2)] if m else self.labels[:2]
            return json.dumps({"winner": rng.choice(pair), "deciding_finding": "Decisive lab discriminator.", "margin": rng.choice(["clear", "narrow"])})

        # 10. Sealed Appeals subphases
        if '"action": "appeal|uphold"' in user:
            m_v0 = re.search(r'Sealed provisional verdict:\s*\(([A-J])\)', user)
            v0 = m_v0.group(1) if m_v0 else None
            allowed = [l for l in self.labels if l != v0]
            if rng.random() < 0.6 and allowed:
                return json.dumps({"action": "appeal", "replacement": rng.choice(allowed), "grounds": "Alternative fits negative finding."})
            return json.dumps({"action": "uphold", "replacement": None, "grounds": "Provisional verdict holds."})
        if '"stands_against_appeal":' in user:
            return json.dumps({"stands_against_appeal": rng.choice([True, False]), "rebuttal": "Provisional verdict accounts for timing."})
        if '"action": "advance|uphold"' in user:
            allowed = self._pick_allowed(rng, user)
            if rng.random() < 0.7 and allowed:
                return json.dumps({"action": "advance", "replacement": rng.choice(allowed), "reason": "Strongest appeal."})
            return json.dumps({"action": "uphold", "replacement": None, "reason": "Appeals unconvincing."})

        # Default: standard benchmark JSON (respecting restricted `<one of X, Y>` when present)
        allowed = self._pick_allowed(rng, user)
        return json.dumps({"label": rng.choice(allowed), "rationale": "Decisive clinical synthesis."})

    def stream(self, batch, probes=None, sampling=None):
        for i, (messages, seed) in enumerate(batch):
            ans = self._reply(messages, seed)
            yield i, Out(answer=ans, think_tokens=40, n_tokens=60, finish="stop", think=f"think {seed}")


# ---- 1. Verify all 12 protocols are registered
reg = set(list_protocols())
assert {"debate", "independent", *ALL_10}.issubset(reg), f"missing protocols: {set(ALL_10) - reg}"
print(f"1. all {len(ALL_10) + 2} protocols registered: {sorted(reg)}")


# ---- 2. Full 11-protocol run on shared Ranked Top-2 Round 0 (`configs/panel/healthcare_10protocols_ranked_top2.yaml`)
td1 = tempfile.mkdtemp()
try:
    cfg_path = os.path.join(ROOT, "configs", "panel", "healthcare_10protocols_ranked_top2.yaml")
    cfg = S.load_experiment(cfg_path, {"sample": {"n_items": 6, "seed": 0}})
    json.dump(cfg, open(os.path.join(td1, "panel_config.json"), "w"))
    app = PanelApp(cfg)
    eng = ProtocolFakeEngine(cfg["benchmark_spec"])
    runs = app.runs(6, 1, 0)
    Runner(app, eng, td1, wave=100, save_logs=True, log=lambda m: None).run(runs)

    recs, items = M.load_records(td1)
    failed_recs = [r for r in recs if (r.get("parsed") or {}).get("failed") and r.get("finish") != "protocol"]
    assert not failed_recs, f"unexpected parse failures: {failed_recs[:3]}"

    m = report(td1, n_boot=30, quiet=True)
    assert m["items"] == 6, m
    assert set(m["per_round"]) == {"debate", *ALL_10}
    for p in ALL_10:
        last_agg = m["per_round"][p][-1]["aggregators"]["protocol"]
        assert last_agg["coverage"] == 1.0, (p, last_agg)
        assert m["dynamics"][p]["proposal_coverage_any_rank"] >= m["dynamics"][p]["proposal_coverage"]
    # C(11, 2) = 55 pairwise bootstrap comparisons!
    pair_boots = [k for k in m["bootstrap"] if " - " in k and ": round " not in k]
    assert len(pair_boots) == 55, f"expected 55 pairwise comparisons, got {len(pair_boots)}"
    assert "PARTIAL" not in open(os.path.join(td1, "metrics.md")).read()

    lr = load_run(td1)
    assert set(ALL_10).issubset(set(lr.calls["protocol"].dropna().unique()))

    # Deterministic resume replay check (0 new records + exact state equality across all 11 protocols)
    rec_path = os.path.join(td1, "records_shard0of1.jsonl")
    n_before = len(open(rec_path).readlines())
    app2 = PanelApp(cfg)
    runs2 = app2.runs(6, 1, 0)
    Runner(app2, eng, td1, wave=100, save_logs=True, log=lambda m: None).run(runs2)
    assert len(open(rec_path).readlines()) == n_before, "resume added unexpected records!"
    for r1, r2 in zip(runs, runs2):
        assert r1.state["proto_state"] == r2.state["proto_state"], f"resume proto_state mismatch on {r1.id}"
    print("2. all 10 protocols + debate on shared Ranked Top-2 R0 + report + 55-pair bootstrap + exact resume ok")
finally:
    shutil.rmtree(td1)


# ---- 3. 1-answer Round 0 with forced K=1 unanimous, K=0 all-failed, and K>=2 split across all 10 protocols
td2 = tempfile.mkdtemp()
try:
    cfg1 = S.load_experiment(None, {
        "benchmark": "healthcare",
        "sample": {"n_items": 3, "seed": 1},
        "agents": {"n": 4},
        "rounds": 5,
        "protocols": ALL_10,
        "aggregators": ["protocol", "vote_then_judge", "plurality"],
        "primary_aggregator": "protocol",
        "orchestrator": {"on_initial": False},
    })
    json.dump(cfg1, open(os.path.join(td2, "panel_config.json"), "w"))
    app1 = PanelApp(cfg1)
    eng1 = ProtocolFakeEngine(cfg1["benchmark_spec"])
    runs1 = app1.runs(3, 1, 1)
    # Pre-seed R0: item 0 = K=0 all failed, item 1 = K=1 unanimous ("A"), item 2 = K=4 split ("A","B","C","D")
    rec_path2 = os.path.join(td2, "records_shard0of1.jsonl")
    with open(rec_path2, "w") as f:
        for i, ag in enumerate(app1.agents):
            f.write(json.dumps({"key": f"{runs1[0].id}|1|initial|{ag}", "run": runs1[0].id, "t": 1, "phase": "initial",
                                "agent": ag, "parsed": {"failed": True}, "answer": "", "think_tokens": 0, "n_tokens": 0,
                                "finish": "stop", "attempts": 3, "seed": i, "time": 1.0}) + "\n")
            f.write(json.dumps({"key": f"{runs1[1].id}|1|initial|{ag}", "run": runs1[1].id, "t": 1, "phase": "initial",
                                "agent": ag, "parsed": {"label": "A", "rationale": "unanimous"}, "answer": "{}",
                                "think_tokens": 10, "n_tokens": 10, "finish": "stop", "attempts": 1, "seed": i, "time": 1.0}) + "\n")
            lab = ["A", "B", "C", "D"][i]
            f.write(json.dumps({"key": f"{runs1[2].id}|1|initial|{ag}", "run": runs1[2].id, "t": 1, "phase": "initial",
                                "agent": ag, "parsed": {"label": lab, "rationale": f"case for {lab}"}, "answer": "{}",
                                "think_tokens": 10, "n_tokens": 10, "finish": "stop", "attempts": 1, "seed": i, "time": 1.0}) + "\n")
    Runner(app1, eng1, td2, wave=100, save_logs=True, log=lambda m: None).run(runs1)
    m2 = report(td2, n_boot=20, quiet=True)
    assert m2["items"] == 3, m2
    assert "PARTIAL" not in open(os.path.join(td2, "metrics.md")).read()
    # K=1 independent_audit must make 0 LLM calls on item 1 and still return "A"!
    recs2, _ = M.load_records(td2)
    audit_k1_calls = [r for r in recs2 if r["run"] == runs1[1].id and r["phase"].startswith("rev:independent_audit")]
    assert len(audit_k1_calls) == 0, f"K=1 independent_audit should use 0 calls, got {len(audit_k1_calls)}"
    audit_k1_dec = [r for r in recs2 if r["run"] == runs1[1].id and r["phase"] == "dec:independent_audit"]
    assert len(audit_k1_dec) == 1 and audit_k1_dec[0]["parsed"]["label"] == "A"
    # K=0: ranked_ballot and sealed_appeals must both abstain with 0 revision calls and failed=True
    for pid in ("ranked_ballot", "sealed_appeals"):
        k0_calls = [r for r in recs2 if r["run"] == runs1[0].id and r["phase"].startswith(f"rev:{pid}")]
        assert len(k0_calls) == 0, f"K=0 {pid} should emit 0 revision calls, got {len(k0_calls)}"
        k0_dec = [r for r in recs2 if r["run"] == runs1[0].id and r["phase"] == f"dec:{pid}"]
        assert len(k0_dec) == 1 and k0_dec[0]["parsed"].get("failed") is True, (pid, k0_dec)
    print("3. 1-answer R0 edge cases (K=0 all-failed, K=1 unanimous, K=4 split) across all 10 protocols ok")
finally:
    shutil.rmtree(td2)


# ---- 4. helpers.neutralize_rationale strips rank-leakage clauses
from steering_agents.panel.protocols.helpers import dedup_rationales, neutralize_rationale

r_leak1 = "Elevated troponin supports B, making it less likely than A."
r_leak2 = "This is the second-best option after A, though ECG changes fit."
n1, mod1 = neutralize_rationale(r_leak1)
n2, mod2 = neutralize_rationale(r_leak2)
assert mod1 and "less likely than" not in n1.lower() and "troponin" in n1.lower(), (n1, mod1)
assert mod2 and "second-best" not in n2.lower(), (n2, mod2)
ded = dedup_rationales(
    {"endorsements": [{"rank": 2, "rationale": r_leak1}]},
    "run_n", "seed", neutralize=True,
)
assert "less likely than" not in ded.lower(), ded
print("4. helpers.neutralize_rationale strips Qwen rank-leakage clauses ok")


# ---- 5. ranked_ballot: standalone orch enable, IRV tie with unique rank-1 plurality, funnel 0-score drop
from steering_agents.mas import Call
from steering_agents.panel.protocols import build as build_protocol, normalize_r0
from steering_agents.panel.protocols.base import RoundCtx


def get_protocol(name, params=None):
    return build_protocol({"id": name, "type": name, "params": params or {}})

cfg_rb = S.load_experiment(None, {
    "benchmark": "healthcare",
    "sample": {"n_items": 1, "seed": 2},
    "agents": {"n": 4},
    "rounds": 4,
    "protocols": ["ranked_ballot"],
    "aggregators": ["protocol"],
    "primary_aggregator": "protocol",
    "orchestrator": {"on_initial": False},
})
assert cfg_rb["orchestrator"]["enabled"] is True, "standalone ranked_ballot + [protocol] must enable orchestrator"
rb_proto = get_protocol("ranked_ballot")
# Exact IRV tie with unique rank-1 plurality: A>B>C, A>C>B, B>C>A, C>B>A (rank-1 plurality=A, Borda A=B=C=8 -> 2-2 tie!)
rb_r0_raw = {
    "a1": {"label": "A", "answers": [{"label": "A", "rationale": "r1"}, {"label": "B", "rationale": "r2"}, {"label": "C", "rationale": "r3"}]},
    "a2": {"label": "A", "answers": [{"label": "A", "rationale": "r1"}, {"label": "C", "rationale": "r2"}, {"label": "B", "rationale": "r3"}]},
    "a3": {"label": "B", "answers": [{"label": "B", "rationale": "r1"}, {"label": "C", "rationale": "r2"}, {"label": "A", "rationale": "r3"}]},
    "a4": {"label": "C", "answers": [{"label": "C", "rationale": "r1"}, {"label": "B", "rationale": "r2"}, {"label": "A", "rationale": "r3"}]},
}
rb_r0 = normalize_r0(rb_r0_raw, cfg_rb["benchmark_spec"])
rb_st = rb_proto.init_state("run_rb", rb_r0, cfg_rb)
rb_hist = [rb_r0_raw, rb_r0_raw, rb_r0_raw, rb_r0_raw, rb_r0_raw]
assert rb_proto.orchestrator_policy(rb_st, rb_hist, cfg_rb) == "always", "IRV tie with unique rank-1 plurality must force orchestrator"
rb_ctx = RoundCtx(
    run_id="run_rb", task="Case", spec=cfg_rb["benchmark_spec"], cfg=cfg_rb, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=rb_r0, history=rb_hist, state=rb_st,
    item_input={"question": "Stem\nAnswer Choices: (A) optA (B) optB (C) optC", "options": {l: f"opt{l}" for l in cfg_rb["benchmark_spec"]["labels"]}},
)
rtask = rb_proto.readout_task(rb_st, rb_hist, rb_ctx)
assert rtask is not None and "(J)" not in rtask, rtask
# Funnel drops 0-score unsupported options (only A, B, C got votes out of A..J -> next slate == {A,B,C})
rb_st_after_r1 = rb_proto.apply(rb_st, 1, "", rb_r0_raw, rb_ctx)
assert set(rb_st_after_r1["active_slate_per_round"]["2"]) == {"A", "B", "C"}, rb_st_after_r1["active_slate_per_round"]
dec_orch = rb_proto.decide(rb_st, rb_hist, {"label": "A", "rationale": "tiebreak"}, rb_ctx)
assert dec_orch["label"] == "A" and dec_orch["method"] == "irv_orch", dec_orch
print("5. ranked_ballot IRV tie orch-trigger + standalone orch enable + funnel 0-score drop ok")


# ---- 6. independent_audit: strict parser validation + all-failed audits skip runoff & abstain
ia_proto = get_protocol("independent_audit")
cfg_ia = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 3}, "agents": {"n": 4},
    "rounds": 2, "protocols": ["independent_audit"], "aggregators": ["protocol"],
})
ia_r0_raw = {
    "a1": {"label": "A", "rationale": "x"}, "a2": {"label": "B", "rationale": "y"},
    "a3": {"label": "A", "rationale": "x"}, "a4": {"label": "B", "rationale": "y"},
}
ia_r0 = normalize_r0(ia_r0_raw, cfg_ia["benchmark_spec"])
ia_st = ia_proto.init_state("run_ia", ia_r0, cfg_ia)
ia_ctx = RoundCtx(
    run_id="run_ia", task="Case", spec=cfg_ia["benchmark_spec"], cfg=cfg_ia, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ia_r0, history=[ia_r0_raw], state=ia_st,
    item_input={"question": "Stem", "options": {l: f"opt{l}" for l in cfg_ia["benchmark_spec"]["labels"]}},
)
c_fal = Call("run_ia", 2, "rev:independent_audit:audit", "aud_A_falsify", [], info={"role": "falsify", "option": "A"})
c_sup = Call("run_ia", 2, "rev:independent_audit:audit", "aud_A_match", [], info={"role": "match", "option": "A"})
assert ia_proto.parse(c_fal, json.dumps({"option": "A", "hard_contradictions": [], "wrong_target_step": False, "missing_required_clues": [], "fatal_flaw": False}), ia_ctx) is not None
assert ia_proto.parse(c_fal, json.dumps({"option": "A", "hard_contradictions": [], "wrong_target_step": False, "missing_required_clues": [], "fatal_flaw": "unknown"}), ia_ctx) is None
assert ia_proto.parse(c_sup, json.dumps({"option": "A", "specific_supports": ["ok"], "support_score": 2}), ia_ctx) is not None
assert ia_proto.parse(c_sup, json.dumps({"option": "A", "specific_supports": ["ok"], "support_score": 99}), ia_ctx) is None
assert ia_proto.parse(c_sup, json.dumps({"option": "A", "specific_supports": ["ok"], "support_score": True}), ia_ctx) is None
# All audits fail -> must NOT set top2_tie and must emit failed=True
ia_st_fail = ia_proto.apply(ia_st, 1, "audit", {"aud_A_falsifier": {"failed": True}, "aud_A_supporter": {"failed": True},
                                                "aud_B_falsifier": {"failed": True}, "aud_B_supporter": {"failed": True}}, ia_ctx)
assert ia_st_fail["top2_tie"] is False, ia_st_fail
assert ia_proto.calls(RoundCtx(**{**ia_ctx.__dict__, "state": ia_st_fail}), 2, "") == []
ia_dec_fail = ia_proto.decide(ia_st_fail, [ia_r0_raw, {}, {}], None, RoundCtx(**{**ia_ctx.__dict__, "state": ia_st_fail}))
assert ia_dec_fail.get("failed") is True and ia_dec_fail.get("reason") == "all_audits_failed", ia_dec_fail
print("6. independent_audit strict parser + all-failed abstention ok")


# ---- 7. pairwise_tournament: total failure abstains, Copeland rematch = 1.0, K=1 failed nomination passthrough, finalist-only readout
pt_proto = get_protocol("pairwise_tournament")
cfg_pt = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 4}, "agents": {"n": 4},
    "rounds": 3, "protocols": ["pairwise_tournament"], "aggregators": ["protocol"],
})
pt_r0_raw = {
    "a1": {"label": "A", "rationale": "x"}, "a2": {"label": "B", "rationale": "y"},
    "a3": {"label": "C", "rationale": "z"}, "a4": {"label": "D", "rationale": "w"},
}
pt_r0 = normalize_r0(pt_r0_raw, cfg_pt["benchmark_spec"])
pt_st = pt_proto.init_state("run_pt", pt_r0, cfg_pt)
pt_ctx = RoundCtx(
    run_id="run_pt", task="Case", spec=cfg_pt["benchmark_spec"], cfg=cfg_pt, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=pt_r0, history=[pt_r0_raw], state=pt_st,
    item_input={"question": "Stem\nAnswer Choices: (A) a (B) b (C) c (D) d", "options": {l: f"opt{l}" for l in cfg_pt["benchmark_spec"]["labels"]}},
)
# Total failure across R1, R2, R3 -> abstain (never crown non-finalist!)
st1 = pt_proto.apply(pt_st, 1, "m1", {}, pt_ctx)
st2 = pt_proto.apply(st1, 2, "m2", {}, RoundCtx(**{**pt_ctx.__dict__, "state": st1}))
pt_dec_fail = pt_proto.decide(st2, [pt_r0_raw, {}, {}, {a: {"failed": True} for a in ("a1", "a2", "a3", "a4")}], None, RoundCtx(**{**pt_ctx.__dict__, "state": st2}))
assert pt_dec_fail.get("failed") is True, pt_dec_fail
# Copeland rematch: R1 tie (0.5-0.5) on a 2-option pair resolved in R2 -> winner gets 1.0, loser 0.0 (sum=1.0, not 1.5)
pt_r0_2_raw = {
    "a1": {"label": "A", "rationale": "x"}, "a2": {"label": "B", "rationale": "y"},
    "a3": {"label": "A", "rationale": "x"}, "a4": {"label": "B", "rationale": "y"},
}
pt_r0_2 = normalize_r0(pt_r0_2_raw, cfg_pt["benchmark_spec"])
pt_st2 = pt_proto.init_state("run_pt2", pt_r0_2, cfg_pt)
pt_ctx2 = RoundCtx(**{**pt_ctx.__dict__, "run_id": "run_pt2", "r0": pt_r0_2, "history": [pt_r0_2_raw], "state": pt_st2})
m1_calls = pt_proto.calls(pt_ctx2, 1, "m1")
assert len(m1_calls) == 2
st_tie = pt_proto.apply(pt_st2, 1, "m1", {
    m1_calls[0].agent: {"winner": "A", "deciding_finding": "f1", "margin": "narrow"},
    m1_calls[1].agent: {"winner": "B", "deciding_finding": "f2", "margin": "narrow"},
}, pt_ctx2)
assert st_tie["points"]["A"] == 0.5 and st_tie["points"]["B"] == 0.5, st_tie["points"]
pt_ctx_tie = RoundCtx(**{**pt_ctx2.__dict__, "state": st_tie})
m2_calls = pt_proto.calls(pt_ctx_tie, 2, "m2")
assert len(m2_calls) >= 2
st_rem = pt_proto.apply(st_tie, 2, "m2", {
    c.agent: {"winner": "A", "deciding_finding": "f3", "margin": "clear"} for c in m2_calls
}, pt_ctx_tie)
assert st_rem["points"]["A"] == 1.0 and st_rem["points"]["B"] == 0.0, st_rem["points"]
# Readout task only shows the 2 finalists
st_fin = dict(st_rem, finalists=["A", "B"])
pt_rtask = pt_proto.readout_task(st_fin, [pt_r0_raw, {}, {}, {}], RoundCtx(**{**pt_ctx.__dict__, "state": st_fin}))
assert "(A)" in pt_rtask and "(B)" in pt_rtask and "(C)" not in pt_rtask and "(D)" not in pt_rtask, pt_rtask
# K=1 failed nomination cleanly passes through c1
pt_r0_k1_raw = {a: {"label": "A", "rationale": "x"} for a in ("a1", "a2", "a3", "a4")}
pt_r0_k1 = normalize_r0(pt_r0_k1_raw, cfg_pt["benchmark_spec"])
st_k1 = pt_proto.init_state("run_pt_k1", pt_r0_k1, cfg_pt)
st_k1_after = pt_proto.apply(st_k1, 1, "nominate", {a: {"failed": True} for a in ("a1", "a2", "a3", "a4")}, RoundCtx(**{**pt_ctx.__dict__, "state": st_k1, "r0": pt_r0_k1}))
assert st_k1_after["nomination_failed"] is True and st_k1_after["finalists"] == ["A"] and st_k1_after["schedule_r1"] == [], st_k1_after
dec_k1 = pt_proto.decide(st_k1_after, [pt_r0_k1_raw, {}, {}, {}], None, RoundCtx(**{**pt_ctx.__dict__, "state": st_k1_after, "r0": pt_r0_k1}))
assert dec_k1["label"] == "A", dec_k1
print("7. pairwise_tournament failure abstention + Copeland rematch 1.0 + K=1 passthrough + finalist-only readout ok")


# ---- 8. evidence_board: default_orchestrator_policy, clerk non-list safety, same-option reject, 0-ruling UNREVIEWED
eb_proto = get_protocol("evidence_board")
cfg_eb = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 5}, "agents": {"n": 4},
    "rounds": 5, "protocols": ["evidence_board"], "aggregators": ["protocol"],
})
assert cfg_eb["protocol_specs"][0]["orchestrator_policy"] == "on_tie", cfg_eb["protocol_specs"][0]
eb_st = eb_proto.init_state("run_eb", ia_r0, cfg_eb)
eb_ctx = RoundCtx(
    run_id="run_eb", task="Case", spec=cfg_eb["benchmark_spec"], cfg=cfg_eb, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ia_r0, history=[ia_r0_raw], state=eb_st, item_input=ia_ctx.item_input,
)
# Clerk non-list must return None, not raise TypeError
assert eb_proto.parse(Call("run_eb", 2, "rev:evidence_board:clerk", "clerk", []), '{"additions": [], "challenges": true}', eb_ctx) is None
# Same option for `for` and `against` must be rejected
assert eb_proto.parse(
    Call("run_eb", 2, "rev:evidence_board:post", "a1", []),
    json.dumps({"for": {"option": "A", "text": "p"}, "against": {"option": "A", "text": "c"}, "challenge": None}),
    eb_ctx,
) is None
# 0 rulings in vet marks entry UNREVIEWED (never STANDS)
eb_st["columns"]["A"]["for"][0]["challenge"] = {"text": "challenged", "round": 1}
eb_st_vet = eb_proto.apply(eb_st, 4, "vet", {a: {"failed": True} for a in ("a1", "a2", "a3", "a4")}, eb_ctx)
assert eb_st_vet["columns"]["A"]["for"][0]["vet"]["status"] == "UNREVIEWED", eb_st_vet["columns"]["A"]["for"][0]["vet"]
print("8. evidence_board orch_policy + clerk non-list safety + same-option reject + UNREVIEWED vet ok")


# ---- 9. sealed_appeals: R1 prompt parity with debate + total R1 failure sets failed=True
sa_proto = get_protocol("sealed_appeals")
deb_proto = get_protocol("debate")
cfg_sa = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 6}, "agents": {"n": 4},
    "rounds": 5, "protocols": ["debate", "sealed_appeals"], "aggregators": ["protocol"],
})
sa_st = sa_proto.init_state("run_sa", ia_r0, cfg_sa)
deb_st = deb_proto.init_state("run_sa", ia_r0, cfg_sa)
sa_ctx = RoundCtx(
    run_id="run_sa", task="Case", spec=cfg_sa["benchmark_spec"], cfg=cfg_sa, fmt=S.answer_instruction(cfg_sa["benchmark_spec"]),
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ia_r0, history=[ia_r0_raw], state=sa_st, item_input=ia_ctx.item_input,
)
deb_ctx = RoundCtx(**{**sa_ctx.__dict__, "state": deb_st})
c_sa = sa_proto.calls(sa_ctx, 1, "r1")
c_deb = deb_proto.calls(deb_ctx, 1, "")
assert [c.messages for c in c_sa] == [c.messages for c in c_deb], "sealed_appeals R1 must match debate R1 prompt exactly"
sa_st_r1_fail = sa_proto.apply(sa_st, 1, "r1", {a: {"failed": True} for a in ("a1", "a2", "a3", "a4")}, sa_ctx)
assert sa_st_r1_fail["failed"] is True and sa_st_r1_fail["provisional"] is None
assert sa_proto.calls(RoundCtx(**{**sa_ctx.__dict__, "state": sa_st_r1_fail}), 2, "appeal") == []
sa_dec_fail = sa_proto.decide(sa_st_r1_fail, [ia_r0_raw], None, RoundCtx(**{**sa_ctx.__dict__, "state": sa_st_r1_fail}))
assert sa_dec_fail.get("failed") is True, sa_dec_fail
print("9. sealed_appeals R1 debate-parity + total R1 failure abstention ok")


# ---- 10. blind_lab: hardened isolation (lowercase option, 'Is B or C', 6-word stem copy, clerk fallback) + numeric mismatch
from steering_agents.panel.protocols.blind_lab import _check_lab_disagreement, _clean_question

bl_proto = get_protocol("blind_lab")
cfg_bl = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 7}, "agents": {"n": 4},
    "rounds": 3, "protocols": ["blind_lab"], "aggregators": ["protocol"],
})
bl_ctx = RoundCtx(
    run_id="run_bl", task="A 45-year-old woman presents with sudden severe tearing chest pain radiating to the back.",
    spec=cfg_bl["benchmark_spec"], cfg=cfg_bl, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ia_r0, history=[ia_r0_raw], state={},
    item_input={"question": "A 45-year-old woman presents with sudden severe tearing chest pain radiating to the back.\nAnswer Choices: (A) dissection (B) PE",
                "options": {l: f"opt{l}" for l in cfg_bl["benchmark_spec"]["labels"]}},
)
assert _clean_question("Does option b cause hyponatremia?", ctx=bl_ctx) is None
assert _clean_question("Is B or C the better choice?", ctx=bl_ctx) is None
assert _clean_question("In a 45-year-old woman with chest pain what is next?", ctx=bl_ctx) is None
assert _clean_question("What causes sudden severe tearing chest pain radiating to the back?", ctx=bl_ctx) is None
assert _clean_question("What is the half-life of intravenous esmolol?", ctx=bl_ctx) is not None
# Clerk fallback re-validates questions and logs isolation_rejected
bl_st = bl_proto.init_state("run_bl", ia_r0, cfg_bl)
bl_st_clerk = bl_proto.apply(
    bl_st, 1, "clerk",
    {"clerk": {"questions": ["Is option b better than option a?", "What is the half-life of intravenous esmolol?"]}},
    RoundCtx(**{**bl_ctx.__dict__, "state": bl_st}),
)
assert len(bl_st_clerk["lab_questions"]) == 1 and "esmolol" in bl_st_clerk["lab_questions"][0], bl_st_clerk
assert bl_st_clerk["isolation_rejected"] >= 1
# Numeric mismatch on SAME unit flags disagreed; subset/extra-unit or paraphrase does NOT flag disagreed
dis, st_lbl, _, reasons = _check_lab_disagreement(
    [{"answer": "The standard loading dose is 10 mg IV.", "confidence": "high"},
     {"answer": "The standard loading dose is 100 mg IV.", "confidence": "high"}],
    0.20,
)
assert dis is True and st_lbl == "disagreed" and "numeric_mismatch" in reasons, (dis, st_lbl, reasons)
dis_sub, st_sub, _, _ = _check_lab_disagreement(
    [{"answer": "Serum lipase rises above 3x ULN.", "confidence": "high"},
     {"answer": "Lipase rises above 3x ULN within 4 to 8 hours.", "confidence": "high"}],
    0.25,
)
assert dis_sub is False and st_sub == "agreed", (dis_sub, st_sub)
dis_para, st_para, _, _ = _check_lab_disagreement(
    [{"answer": "Propranolol blocks peripheral T4 to T3 deiodination.", "confidence": "high"},
     {"answer": "Non-selective beta-blockers inhibit conversion of thyroxine to triiodothyronine.", "confidence": "high"}],
    0.25,
)
assert dis_para is False and st_para == "indeterminate", (dis_para, st_para)
print("10. blind_lab isolation hardening + clerk re-validation + numeric/paraphrase agreement ok")


# ---- 11. courtroom: K=8 default all-candidate coverage + strict partial brief/closing rejection
ct_proto = get_protocol("courtroom")
cfg_ct = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 8}, "agents": {"n": 4},
    "rounds": 4, "protocols": ["courtroom"], "aggregators": ["protocol"],
})
ct_r0_8_raw = {
    "a1": {"label": "A", "answers": [{"label": "A", "rationale": "rA"}, {"label": "E", "rationale": "rE"}]},
    "a2": {"label": "B", "answers": [{"label": "B", "rationale": "rB"}, {"label": "F", "rationale": "rF"}]},
    "a3": {"label": "C", "answers": [{"label": "C", "rationale": "rC"}, {"label": "G", "rationale": "rG"}]},
    "a4": {"label": "D", "answers": [{"label": "D", "rationale": "rD"}, {"label": "H", "rationale": "rH"}]},
}
ct_r0_8 = normalize_r0(ct_r0_8_raw, cfg_ct["benchmark_spec"])
ct_st8 = ct_proto.init_state("run_ct8", ct_r0_8, cfg_ct)
assert len(ct_st8["pool"]) == 8 and ct_st8["dropped_candidates"] == [], ct_st8
ct_ctx8 = RoundCtx(
    run_id="run_ct8", task="Case", spec=cfg_ct["benchmark_spec"], cfg=cfg_ct, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ct_r0_8, history=[ct_r0_8_raw], state=ct_st8, item_input=ia_ctx.item_input,
)
# Partial brief (only 1 of 2 assigned options) must fail parse; closing without weakest_point must fail parse
c_open = Call("run_ct8", 2, "rev:courtroom:opening", "a1", [], info={"assigned": ["A", "E"]})
assert ct_proto.parse(c_open, json.dumps({"briefs": [{"option": "A", "case": "ok"}, {"option": "E", "case": "ok"}]}), ct_ctx8) is not None
assert ct_proto.parse(c_open, json.dumps({"briefs": [{"option": "A", "case": "only A"}]}), ct_ctx8) is None
c_close = Call("run_ct8", 4, "rev:courtroom:closing", "a1", [], info={"assigned": ["A", "E"]})
assert ct_proto.parse(
    c_close,
    json.dumps({"closings": [{"option": "A", "rebuttal": "r", "weakest_point": "w"}, {"option": "E", "rebuttal": "r", "weakest_point": "w"}]}),
    ct_ctx8,
) is not None
assert ct_proto.parse(
    c_close,
    json.dumps({"closings": [{"option": "A", "rebuttal": "r", "weakest_point": ""}, {"option": "E", "rebuttal": "r", "weakest_point": "w"}]}),
    ct_ctx8,
) is None
print("11. courtroom K=8 full coverage + strict multi-option brief/closing validation ok")


# ---- 12. corridor_consults: deterministic `changed` derivation + failed-partner skip
cc_proto = get_protocol("corridor_consults")
cfg_cc = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 9}, "agents": {"n": 4},
    "rounds": 4, "protocols": ["corridor_consults"], "aggregators": ["protocol"],
})
cc_r0_raw = {
    "a1": {"label": "A", "rationale": "rA"},
    "a2": {"failed": True},
    "a3": {"label": "C", "rationale": "rC"},
    "a4": {"label": "D", "rationale": "rD"},
}
cc_r0 = normalize_r0(cc_r0_raw, cfg_cc["benchmark_spec"])
cc_st = cc_proto.init_state("run_cc", cc_r0, cfg_cc)
cc_ctx = RoundCtx(
    run_id="run_cc", task="Case", spec=cfg_cc["benchmark_spec"], cfg=cfg_cc, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=cc_r0, history=[cc_r0_raw], state=cc_st, item_input=ia_ctx.item_input,
)
# Find who is paired with failed partner a2 in round 1 — that agent must be skipped!
r1_partner_of_a2 = cc_st["schedule"][0]["a2"]
r1_calls = cc_proto.calls(cc_ctx, 1, "c1")
called_agents = {c.agent for c in r1_calls}
assert r1_partner_of_a2 not in called_agents, f"agent paired with failed a2 should be skipped: {called_agents}"
# Deterministic changed derivation: a3 had R0="C", prov="D", but model claims changed=False -> stored changed must be True!
c_a3 = Call("run_cc", 2, "rev:corridor_consults:c1", "a3", [])
parsed_a3 = cc_proto.parse(
    c_a3,
    json.dumps({"partner_best_point": "p", "partner_weakest_point": "w", "provisional_label": "D", "changed": False}),
    cc_ctx,
)
assert parsed_a3["changed"] is True and parsed_a3["self_reported_changed"] is False, parsed_a3
cc_st2 = cc_proto.apply(cc_st, 1, "c1", {"a3": parsed_a3}, cc_ctx)
note_a3 = cc_st2["notes"]["a3"][0]
assert note_a3["changed"] is True and note_a3["self_reported_changed"] is False, note_a3
print("12. corridor_consults deterministic changed derivation + failed-partner skip ok")


# ---- 13. metrics.py: sparse-voting label_changes, primary="orchestrator" w/ on_initial=False, interrupted tie-break judge
td3 = tempfile.mkdtemp()
try:
    cfg_m = S.load_experiment(None, {
        "benchmark": "healthcare",
        "sample": {"n_items": 2, "seed": 10},
        "agents": {"n": 4},
        "rounds": 4,
        "protocols": ["courtroom"],
        "aggregators": ["orchestrator", "vote_then_judge", "plurality"],
        "primary_aggregator": "orchestrator",
        "orchestrator": {"on_initial": False},
    })
    json.dump(cfg_m, open(os.path.join(td3, "panel_config.json"), "w"))
    app_m = PanelApp(cfg_m)
    runs_m = app_m.runs(2, 1, 10)
    # Build synthetic records: item 0 has R0=[A,B,A,B] -> R4=[C,C,C,C] (all 4 changed!) + done_orch;
    # item 1 has R0=[A,B,A,B] -> R4=[A,B,A,B] (tied!) + orch:courtroom
    with open(os.path.join(td3, "runs_shard0of1.jsonl"), "w") as rf:
        for r in runs_m:
            rf.write(json.dumps({"run": r.id, **r.item}) + "\n")
    recs_m = []
    for idx, r in enumerate(runs_m):
        for i, ag in enumerate(app_m.agents):
            recs_m.append({"key": f"{r.id}|1|initial|{ag}", "run": r.id, "t": 1, "phase": "initial", "agent": ag,
                           "parsed": {"label": "A" if i % 2 == 0 else "B", "rationale": "r0"},
                           "think_tokens": 5, "n_tokens": 10, "finish": "stop", "attempts": 1})
        for rr in (1, 2, 3):
            recs_m.append({"key": f"{r.id}|{rr+1}|done:courtroom|protocol", "run": r.id, "t": rr + 1, "phase": "done:courtroom",
                           "agent": "protocol", "parsed": {"completed": True}, "think_tokens": 0, "n_tokens": 0, "finish": "protocol"})
        r4_labs = ["C", "C", "C", "C"] if idx == 0 else ["A", "B", "A", "B"]
        for ag, lab in zip(app_m.agents, r4_labs):
            recs_m.append({"key": f"{r.id}|5|rev:courtroom|{ag}", "run": r.id, "t": 5, "phase": "rev:courtroom", "agent": ag,
                           "parsed": {"label": lab, "rationale": "r4"},
                           "think_tokens": 5, "n_tokens": 10, "finish": "stop", "attempts": 1})
        if idx == 0:
            recs_m.append({"key": f"{r.id}|5|done_orch:courtroom|protocol", "run": r.id, "t": 5, "phase": "done_orch:courtroom",
                           "agent": "protocol", "parsed": {"skipped": True}, "think_tokens": 0, "n_tokens": 0, "finish": "protocol"})
        else:
            recs_m.append({"key": f"{r.id}|5|orch:courtroom|orchestrator", "run": r.id, "t": 5, "phase": "orch:courtroom",
                           "agent": "orchestrator", "parsed": {"label": "A", "rationale": "judge"},
                           "think_tokens": 5, "n_tokens": 10, "finish": "stop", "attempts": 1})
    rec_path3 = os.path.join(td3, "records_shard0of1.jsonl")
    with open(rec_path3, "w") as f:
        for rc in recs_m:
            f.write(json.dumps(rc) + "\n")
    m3 = report(td3, n_boot=20, quiet=True)
    assert m3["items"] == 2
    # Sparse-voting label_changes must count R0->R4 changes (4 agents changed on item 0, 0 on item 1)
    assert m3["dynamics"]["courtroom"]["label_changes"] == 4, m3["dynamics"]["courtroom"]
    # Now drop orch:courtroom on item 1 (simulating an interrupted tie-break judge) -> item 1 must become partial!
    with open(rec_path3, "w") as f:
        for rc in recs_m:
            if rc["phase"] != "orch:courtroom":
                f.write(json.dumps(rc) + "\n")
    m3_part = report(td3, n_boot=20, quiet=True)
    assert m3_part["items"] == 1 and m3_part["items_partial"] == 1, m3_part
    assert "1 item(s) that reached fewer rounds are left out" in open(os.path.join(td3, "metrics.md")).read()
    # panel_dynamics.py must handle sparse-voting courtroom without KeyError
    import panel_dynamics as PD
    pd_cfg, pd_by = PD.load(td3, "courtroom")
    pd_res = PD.dynamics(pd_cfg, pd_by)
    assert pd_res["items"] == 1, pd_res
    print("13. metrics sparse-voting label_changes + primary=orchestrator (on_initial=False) + interrupted tie-break judge + panel_dynamics ok")
finally:
    shutil.rmtree(td3)


# ---- 14. Claude-review regression checks: neutral mm_conference / dissent_hearing, shared tie-break restriction, lowercase evidence_board IDs, sealed_appeals requires_think
mm_proto = get_protocol("mm_conference")
cfg_mm = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 11}, "agents": {"n": 4},
    "rounds": 4, "protocols": ["mm_conference"], "aggregators": ["protocol"],
})
mm_st = {
    "leader": "A", "rival": "B",
    "leader_reports": [{"missed_clue": "c1", "failure_story": "f1", "replacement": "B"}],
    "rival_reports": [{"missed_clue": "c2", "failure_story": "f2", "replacement": "A"}],
    "comparisons": [{"better_grounded_inquest": "leader_flawed", "analysis": "A fails labs."}],
}
mm_tie_row = {"a1": {"label": "A", "rationale": "x"}, "a2": {"label": "B", "rationale": "y"},
              "a3": {"label": "A", "rationale": "x"}, "a4": {"label": "B", "rationale": "y"}}
mm_ctx = RoundCtx(
    run_id="run_mm", task="Case", spec=cfg_mm["benchmark_spec"], cfg=cfg_mm, fmt=S.answer_instruction(cfg_mm["benchmark_spec"]),
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=ia_r0, history=[ia_r0_raw, {}, {}, {}, mm_tie_row], state=mm_st, item_input=ia_ctx.item_input,
)
mm_vote_calls = mm_proto.calls(mm_ctx, 4, "")
assert all("leader_flawed" not in c.messages[-1]["content"] and "(A)" in c.messages[-1]["content"] for c in mm_vote_calls)
mm_rv = mm_proto.readout_view(mm_st, mm_ctx.history, mm_ctx)
assert "Leader:" not in mm_rv and "Tied leading options" in mm_rv, mm_rv
# Tie-break judge rejects untied option "C" across mm_conference, blind_lab, evidence_board, corridor_consults
c_orch = Call("run_mm", 5, "orch:mm_conference", "orchestrator", [])
assert mm_proto.parse_orchestrator(c_orch, json.dumps({"label": "C", "rationale": "untied"}), mm_ctx) is None
assert mm_proto.parse_orchestrator(c_orch, json.dumps({"label": "A", "rationale": "tied"}), mm_ctx)["label"] == "A"
bl_ctx_tie = RoundCtx(**{**bl_ctx.__dict__, "history": [ia_r0_raw, {}, {}, mm_tie_row], "state": bl_st})
assert bl_proto.parse_orchestrator(Call("run_bl", 4, "orch:blind_lab", "orchestrator", []), json.dumps({"label": "C", "rationale": "x"}), bl_ctx_tie) is None
eb_ctx_tie = RoundCtx(**{**eb_ctx.__dict__, "history": [ia_r0_raw, {}, {}, {}, {}, mm_tie_row], "state": eb_st})
assert eb_proto.parse_orchestrator(Call("run_eb", 6, "orch:evidence_board", "orchestrator", []), json.dumps({"label": "C", "rationale": "x"}), eb_ctx_tie) is None
cc_ctx_tie = RoundCtx(**{**cc_ctx.__dict__, "history": [cc_r0_raw, {}, {}, {}, mm_tie_row], "state": cc_st})
assert cc_proto.parse_orchestrator(Call("run_cc", 5, "orch:corridor_consults", "orchestrator", []), json.dumps({"label": "C", "rationale": "x"}), cc_ctx_tie) is None
# dissent_hearing has no "minority" wording in prompts
dh_proto = get_protocol("dissent_hearing")
cfg_dh = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 12}, "agents": {"n": 4},
    "rounds": 5, "protocols": ["dissent_hearing"], "aggregators": ["protocol"],
})
dh_st = dh_proto.init_state("run_dh", ia_r0, cfg_dh)
dh_ctx = RoundCtx(**{**mm_ctx.__dict__, "cfg": cfg_dh, "state": dh_st})
for c in dh_proto.calls(dh_ctx, 1, "present"):
    assert "minority" not in (c.messages[0]["content"] + c.messages[-1]["content"]).lower(), c.messages
# evidence_board lowercase-label ID matching (e.g. harmful-F1 challenged/vetted as HARMFUL-F1)
cfg_bin = S.load_experiment(None, {
    "benchmark": "mental_health", "sample": {"n_items": 1, "seed": 13}, "agents": {"n": 4},
    "rounds": 5, "protocols": ["evidence_board"], "aggregators": ["protocol"],
})
l0, l1 = cfg_bin["benchmark_spec"]["labels"][:2]
assert l0 != l0.upper(), f"expected lowercase label, got {l0!r}"
bin_r0 = normalize_r0({
    "a1": {"label": l0, "rationale": "r1"}, "a2": {"label": l1, "rationale": "r2"},
    "a3": {"label": l0, "rationale": "r1"}, "a4": {"label": l1, "rationale": "r2"},
}, cfg_bin["benchmark_spec"])
bin_st = eb_proto.init_state("run_bin", bin_r0, cfg_bin)
bin_ctx = RoundCtx(
    run_id="run_bin", task="Case", spec=cfg_bin["benchmark_spec"], cfg=cfg_bin, fmt="",
    agents=("a1", "a2", "a3", "a4"), base_systems={a: "sys" for a in ("a1", "a2", "a3", "a4")},
    r0=bin_r0, history=[{}], state=bin_st, item_input={},
)
tid_upper = f"{l0.upper()}-F1"
bin_st2 = eb_proto.apply(bin_st, 1, "post", {
    "a1": {"for": None, "against": None, "challenge": {"target_id": tid_upper, "text": "contradicted"}},
}, bin_ctx)
assert bin_st2["columns"][l0]["for"][0]["challenge"] is not None, bin_st2["columns"][l0]["for"][0]
bin_st3 = eb_proto.apply(bin_st2, 4, "vet", {
    a: {"rulings": [{"target_id": tid_upper, "verdict": "FALLS", "reason": "confirmed"}]} for a in ("a1", "a2", "a3", "a4")
}, RoundCtx(**{**bin_ctx.__dict__, "state": bin_st2}))
assert bin_st3["columns"][l0]["for"][0]["vet"]["status"] == "CONTESTED/WEAKENED"
# sealed_appeals delegates requires_think to DebateProtocol
cfg_think = S.load_experiment(None, {
    "benchmark": "healthcare", "sample": {"n_items": 1, "seed": 14}, "agents": {"n": 4},
    "rounds": 5, "protocols": ["sealed_appeals"], "peers": {"think": {"max_chars": 500}},
})
assert sa_proto.requires_think(cfg_think) is True
print("14. Claude-review fixes (neutral mm/dissent, shared tie-break restriction, lowercase board IDs, sealed_appeals think) ok")

print("ALL 10-PROTOCOL INTEGRATION & REGRESSION TESTS PASSED")
