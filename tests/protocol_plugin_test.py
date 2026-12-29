"""CPU tests for the decoupled Round 0 -> Round 1+ communication protocol plugin system.

Covers canonical R0 normalization, strict isolation, registry validation, torn JSONL recovery, skipped conditional
rounds, authoritative native decisions, per-protocol orchestrator policy, all-pairs bootstrap, multi-rank headroom
metrics, cost accounting, model_slot/sampling routing, replay determinism, and strict --seed-r0 validation.

Run: uv run --offline --with pyyaml --with pandas --with torch python3 tests/protocol_plugin_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.mas import Call, Runner, _repair_jsonl_tail, sys_user
from steering_agents.panel import metrics as M
from steering_agents.panel import spec as S
from steering_agents.panel.aggregate import decide
from steering_agents.panel.analysis import load_run
from steering_agents.panel.app import PanelApp
from steering_agents.panel.fake import FakePanelEngine
from steering_agents.panel.protocols import (
    Protocol,
    RoundCtx,
    list_protocols,
    max_r0_k,
    normalize_r0,
    parse_protocol_specs,
    register,
    unique_candidates,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from panel_report import report


# ---- 1. Canonical R0 normalization, provenance stripping (single & multi), structured endorsements
sp_hc = S.load_benchmark("healthcare")
raw_r0 = {
    "a1": {"label": "(b)", "rationale": "r1", "oracle": True, "_think": "SECRET_THINK",
           "answers": [{"label": "b", "rationale": "first", "gold": "A"}, {"label": "D", "rationale": "second"}]},
    "a2": {"label": "B", "rationale": "solo", "oracle": True, "gold": "A", "meta": {"secret": 1}},
    "a3": {"failed": True},
}
n0 = normalize_r0(raw_r0, sp_hc, include_think=False)
assert n0["a1"]["label"] == "B" and len(n0["a1"]["candidates"]) == 2
assert n0["a1"]["candidates"][0]["extra"] == {} and n0["a1"]["candidates"][1] == {"label": "D", "rank": 2, "rationale": "second", "extra": {}}
assert n0["a1"]["think"] is None and "oracle" not in n0["a1"]
assert n0["a2"]["candidates"] == [{"label": "B", "rank": 1, "rationale": "solo", "extra": {}}]
assert n0["a3"]["failed"] is True and n0["a3"]["candidates"] == []
assert normalize_r0(raw_r0, sp_hc, include_think=True)["a1"]["think"] == "SECRET_THINK"
assert max_r0_k(n0) == 2
pool = unique_candidates(n0)
assert set(pool) == {"B", "D"} and pool["B"]["count"] == 2 and pool["B"]["best_rank"] == 1
assert len(pool["B"]["endorsements"]) == 2 and pool["D"]["endorsements"][0]["rank"] == 2
print("1. normalize_r0 + provenance stripping + endorsements ok")


# ---- 2. Registry & YAML spec parsing (including reserved ids, duplicate registration, params type)
assert {"debate", "independent"}.issubset(set(list_protocols()))
ps = parse_protocol_specs([
    "debate",
    {"id": "debate_tx", "type": "debate", "peers": {"style": "transcript"}, "announce_identity": True},
    {"type": "independent", "rounds": 2},
])
assert [x["id"] for x in ps] == ["debate", "debate_tx", "independent"]
for bad in (
    ["debate", "debate"],
    [{"id": "bad:id", "type": "debate"}],
    [{"id": "initial", "type": "debate"}],
    [{"id": "protocol", "type": "debate"}],
    [{"type": "debate", "params": "not_a_dict"}],
    ["nonexistent_protocol"],
    [{"type": 123}],
):
    try:
        parse_protocol_specs(bad)
        raise SystemExit(f"bad protocol spec not rejected: {bad!r}")
    except ValueError:
        pass
try:
    @register("debate")
    class _DupDebate(Protocol):
        def calls(self, ctx, r, subphase): return []
    raise SystemExit("duplicate registration not rejected")
except ValueError:
    pass
print("2. registry + parse_protocol_specs validation ok")


# ---- 3. Strict R0 isolation (no cross-protocol mutation, no _think leak, no oracle leak, structured item_input)
@register("_test_mutator", overwrite=True)
class _MutatorProtocol(Protocol):
    needs_think = False
    def calls(self, ctx: RoundCtx, r: int, subphase: str):
        assert ctx.cfg["agents"]["oracle"] is None, "oracle leaked into ctx.cfg!"
        assert "_think" not in ctx.history[0].get("a1", {}), "_think leaked into history for needs_think=False!"
        assert "oracle" not in ctx.history[0].get("a1", {}), "oracle leaked into ctx.history[0]!"
        assert ctx.r0["a1"]["think"] is None, "think leaked into r0!"
        assert "options" in ctx.item_input and "gold" not in ctx.item_input, "item_input missing or leaked gold!"
        # Attempt destructive mutation on ctx snapshot
        ctx.history[0]["a1"]["label"] = "J"
        ctx.r0["a1"]["label"] = "J"
        return [Call(ctx.run_id, r + 1, f"rev:{self.id}", a, sys_user(ctx.base_systems[a], f"{ctx.task}\n{ctx.fmt}"))
                for a in ctx.agents]


@register("_test_think_reader", overwrite=True)
class _ThinkReaderProtocol(Protocol):
    needs_think = True
    def calls(self, ctx: RoundCtx, r: int, subphase: str):
        assert ctx.r0["a1"]["think"] == "PRIVATE_REASONING"
        assert ctx.history[0]["a1"]["label"] == "A", "another protocol mutated shared R0 history!"
        return [Call(ctx.run_id, r + 1, f"rev:{self.id}", a, sys_user(ctx.base_systems[a], f"{ctx.task}\n{ctx.fmt}"))
                for a in ctx.agents]


cfg_iso = S.load_experiment(None, {
    "benchmark": "healthcare",
    "agents": {"n": 2, "oracle": {"agents": ["a1"], "text": "gold is {gold}"}},
    "rounds": 1,
    "protocols": ["_test_mutator", "_test_think_reader"],
    "aggregators": ["plurality"],
})
app_iso = PanelApp(cfg_iso)
runs_iso = app_iso.runs(2, 1, 0)
app_iso.apply(runs_iso[0], 1, "initial", {
    "a1": {"label": "A", "rationale": "x", "_think": "PRIVATE_REASONING", "oracle": True},
    "a2": {"label": "B", "rationale": "y", "_think": "OTHER"},
})
app_iso.calls(runs_iso[0], 2, "rev:_test_mutator")
app_iso.calls(runs_iso[0], 2, "rev:_test_think_reader")
print("3. R0 isolation + _think filtering + oracle stripping + item_input ok")


# ---- 4. Adversarial skipped-round Audit (2-round, K=1 zero-call pass-through, orchestrator_policy='never')
#         + Sealed-Appeals-style mixed skipped/voting protocol + 3-protocol all-pairs bootstrap + cost exclusion
@register("_test_audit_2r", overwrite=True)
class _Audit2RProtocol(Protocol):
    """2-round zero-vote audit: K=1 skips BOTH R1 and R2; K>1 runs R1 audit and skips R2 runoff."""
    def n_rounds(self, cfg):
        return 2

    def orchestrator_policy(self, state, history, cfg):
        return "never"

    def init_state(self, run_id, r0, cfg):
        return {"pool": sorted(unique_candidates(r0)), "scores": {}}

    def subphases(self, r, cfg):
        return ["audit"] if r == 1 else ["runoff"]

    def calls(self, ctx: RoundCtx, r: int, subphase: str):
        if len(ctx.state["pool"]) <= 1 or subphase == "runoff":
            return []   # legitimately skip K=1 in R1 and non-tie in R2!
        return [Call(ctx.run_id, r + 1, f"rev:{self.id}:audit", f"auditor_{opt}",
                     sys_user(ctx.base_systems[ctx.agents[0]], f"{ctx.task}\nAUDIT {opt}\n{ctx.fmt}"),
                     info={"model_slot": "base", "sampling": {"temperature": 1.0}})
                for opt in ctx.state["pool"]]

    def apply(self, state, r, subphase, results, ctx):
        scores = dict(state["scores"])
        for ag, res in results.items():
            opt = ag.removeprefix("auditor_")
            scores[opt] = 1 if (res and not res.get("failed")) else 0
        return {"pool": list(state["pool"]), "scores": scores}

    def decide(self, state, history, orch, ctx):
        if not state["pool"]:
            return {"failed": True}
        best = sorted(state["pool"], key=lambda o: (-state["scores"].get(o, 0), o))[0]
        return {"label": best, "k": len(state["pool"])}


@register("_test_appeals_5r", overwrite=True)
class _Appeals5RProtocol(Protocol):
    """5-round appeals: odd run_ids skip R3-R5 (instant uphold); even run_ids vote in R5 + 3-of-4 supermajority."""
    def n_rounds(self, cfg):
        return 5

    def orchestrator_policy(self, state, history, cfg):
        return "never"

    def init_state(self, run_id, r0, cfg):
        pool = sorted(unique_candidates(r0))
        return {"provisional": pool[0] if pool else None, "instant_uphold": (hash(run_id) % 2 == 0), "votes": {}}

    def subphases(self, r, cfg):
        return [""] if r == 5 else [f"s{r}"]

    def calls(self, ctx: RoundCtx, r: int, subphase: str):
        if r >= 3 and ctx.state["instant_uphold"]:
            return []   # legitimately skip R3, R4, AND R5 voting!
        if r == 5:
            return [Call(ctx.run_id, r + 1, f"rev:{self.id}", a,
                         sys_user(ctx.base_systems[a], f"{ctx.task}\nFINAL\n{ctx.fmt}"))
                    for a in ctx.agents]
        return [Call(ctx.run_id, r + 1, f"rev:{self.id}:{subphase}", "a1",
                     sys_user(ctx.base_systems["a1"], f"{ctx.task}\nSTEP {r}\n{ctx.fmt}"))]

    def apply(self, state, r, subphase, results, ctx):
        nxt = dict(state)
        if r == 5 and results:
            nxt["votes"] = {a: (v or {}).get("label") for a, v in results.items()}
        return nxt

    def decide(self, state, history, orch, ctx):
        if state["instant_uphold"] or not state["votes"]:
            return {"label": state["provisional"], "overturned": False}
        from collections import Counter
        top, cnt = Counter(v for v in state["votes"].values() if v).most_common(1)[0]
        if top != state["provisional"] and cnt >= 3:
            return {"label": top, "overturned": True}
        return {"label": state["provisional"], "overturned": False}


td = tempfile.mkdtemp()
try:
    cfg_adv = S.load_experiment(None, {
        "benchmark": "healthcare",
        "sample": {"n_items": 8, "seed": 0},
        "agents": {"n": 4},
        "rounds": 3,
        "protocols": [
            "debate",              # 3 rounds, dense voting
            "_test_audit_2r",      # 2 rounds, K=1 zero-call & K>1 skipped R2, orchestrator_policy='never'
            "_test_appeals_5r",    # 5 rounds, mixed instant-uphold & R5 voting, orchestrator_policy='never'
        ],
        "aggregators": ["plurality", "vote_then_judge", "protocol"],
        "primary_aggregator": "protocol",
    })
    json.dump(cfg_adv, open(os.path.join(td, "panel_config.json"), "w"))
    app_adv = PanelApp(cfg_adv)
    assert app_adv.T == 6   # 1 + max(3, 2, 5)
    eng = FakePanelEngine(cfg_adv["benchmark_spec"], invalid=0.0)
    # Force at least one K=1 unanimous item by seeding run 0's R0 manually through Runner!
    runs_adv = app_adv.runs(8, 1, 0)
    rec_file = os.path.join(td, "records_shard0of1.jsonl")
    with open(rec_file, "w") as f:
        for ag in app_adv.agents:
            f.write(json.dumps({
                "key": f"{runs_adv[0].id}|1|initial|{ag}", "run": runs_adv[0].id, "t": 1, "phase": "initial",
                "agent": ag, "parsed": {"label": "A", "rationale": "unan"}, "answer": "{}",
                "think_tokens": 10, "n_tokens": 10, "finish": "stop", "attempts": 1, "seed": 1, "time": 1.0,
            }) + "\n")
    Runner(app_adv, eng, td, wave=100, save_logs=True, log=lambda m: None).run(runs_adv)

    recs, items = M.load_records(td)
    phases_seen = {r["phase"] for r in recs}
    assert "orch:_test_audit_2r" not in phases_seen, "orchestrator_policy='never' still ran orch!"
    assert "orch:_test_appeals_5r" not in phases_seen, "orchestrator_policy='never' still ran orch!"
    assert "done:_test_audit_2r" in phases_seen and "dec:_test_audit_2r" in phases_seen
    assert "done:_test_appeals_5r" in phases_seen and "dec:_test_appeals_5r" in phases_seen

    m = report(td, n_boot=50, quiet=True)
    # ALL 8 items (including K=1 zero-call audit and instant-uphold appeals!) must remain in the scored cohort!
    assert m["items"] == 8, m
    assert m["rounds_per_protocol"] == {"debate": 3, "_test_audit_2r": 2, "_test_appeals_5r": 5}, m["rounds_per_protocol"]
    assert m["per_round"]["_test_audit_2r"][-1]["aggregators"]["protocol"]["coverage"] == 1.0
    assert m["per_round"]["_test_appeals_5r"][-1]["aggregators"]["protocol"]["coverage"] == 1.0
    # Synthetic records must NOT be counted as LLM calls in cost!
    assert "dec:_test_audit_2r" not in m["cost"] and "done:_test_audit_2r" not in m["cost"]
    assert "dec:_test_audit_2r" in m["synthetic_records"]
    # All 3 pairwise protocol comparisons must exist in bootstrap!
    boot_keys = list(m["bootstrap"])
    assert any(k.startswith("debate - _test_audit_2r") for k in boot_keys), boot_keys
    assert any(k.startswith("debate - _test_appeals_5r") for k in boot_keys), boot_keys
    assert any(k.startswith("_test_audit_2r - _test_appeals_5r") for k in boot_keys), boot_keys
    # analysis.load_run() excludes synthetic dec:/done: records from calls
    lr = load_run(td)
    assert not lr.calls["phase"].str.startswith(("dec:", "done:")).any()

    # Exact resume replay + state equality check
    n_before = len(open(rec_file).readlines())
    app_adv2 = PanelApp(cfg_adv)
    runs_adv2 = app_adv2.runs(8, 1, 0)
    Runner(app_adv2, eng, td, wave=100, save_logs=True, log=lambda m: None).run(runs_adv2)
    assert len(open(rec_file).readlines()) == n_before
    for r1, r2 in zip(runs_adv, runs_adv2):
        assert r1.state["proto_state"] == r2.state["proto_state"], "resume proto_state diverged!"

    # P0-2: Removing dec:_test_appeals_5r must NOT silently fall back to vote_then_judge on final round!
    recs_cut = [r for r in recs if r["phase"] != "dec:_test_appeals_5r"]
    m_cut = M.compute(cfg_adv, recs_cut, items, n_boot=20)
    assert m_cut["rounds_per_protocol"]["_test_appeals_5r"] < 5, "missing native dec: was treated as complete R5!"
    assert decide("protocol", [{"label": "A"}, {"label": "A"}], {"labels": ["A", "B"]}, None, None, expect_native=True) is None
    assert decide("protocol", [{"label": "A"}, {"label": "A"}], {"labels": ["A", "B"]}, {"label": "A"}, {"failed": True}) is None
    print("4. skipped rounds + authoritative native dec + orchestrator_policy + all-pairs bootstrap + cost ok")
finally:
    shutil.rmtree(td)


# ---- 5. P0-5: Torn JSONL tail recovery
td_torn = tempfile.mkdtemp()
try:
    p_torn = os.path.join(td_torn, "records_shard0of1.jsonl")
    open(p_torn, "w").write('{"key":"k1","val":1}\n{"key":"k2","val":2}\n{"key":"torn_frag')
    _repair_jsonl_tail(p_torn)
    with open(p_torn, "a") as f:
        f.write('{"key":"k3","val":3}\n')
    loaded = [json.loads(l) for l in open(p_torn) if l.strip()]
    assert [x["key"] for x in loaded] == ["k1", "k2", "k3"], loaded
    # Valid unterminated line preserved with added newline
    open(p_torn, "w").write('{"key":"k1"}\n{"key":"k2"}')
    _repair_jsonl_tail(p_torn)
    with open(p_torn, "a") as f:
        f.write('{"key":"k3"}\n')
    assert [json.loads(l)["key"] for l in open(p_torn) if l.strip()] == ["k1", "k2", "k3"]
    print("5. torn JSONL tail recovery ok")
finally:
    shutil.rmtree(td_torn)


# ---- 6. P1-9: Multi-answer R0 proposal_coverage_any_rank & lower-rank headroom recovery
cfg_mr = S.load_experiment(None, {"benchmark": "healthcare", "agents": {"n": 2}, "rounds": 1,
                                  "protocols": ["debate"], "aggregators": ["plurality"]})
items_mr = {"q1#t0": {"run": "q1#t0", "gold": "D", "meta": {}}}
recs_mr = [
    {"key": "q1#t0|1|initial|a1", "run": "q1#t0", "t": 1, "phase": "initial", "agent": "a1",
     "parsed": {"label": "A", "rationale": "r", "answers": [{"label": "A", "rationale": "1"}, {"label": "D", "rationale": "2"}]}},
    {"key": "q1#t0|1|initial|a2", "run": "q1#t0", "t": 1, "phase": "initial", "agent": "a2",
     "parsed": {"label": "A", "rationale": "r", "answers": [{"label": "A", "rationale": "1"}, {"label": "C", "rationale": "2"}]}},
    {"key": "q1#t0|2|rev:debate|a1", "run": "q1#t0", "t": 2, "phase": "rev:debate", "agent": "a1", "parsed": {"label": "D", "rationale": "r"}},
    {"key": "q1#t0|2|rev:debate|a2", "run": "q1#t0", "t": 2, "phase": "rev:debate", "agent": "a2", "parsed": {"label": "D", "rationale": "r"}},
]
m_mr = M.compute(cfg_mr, recs_mr, items_mr, n_boot=10)
dyn_mr = m_mr["dynamics"]["debate"]
assert dyn_mr["proposal_coverage"] == 0.0 and dyn_mr["proposal_coverage_any_rank"] == 1.0, dyn_mr
assert dyn_mr["headroom_any_rank"] == {"n": 1, "recovered": 1}, dyn_mr
assert dyn_mr["unanimous_wrong_r0_first"] == 1 and dyn_mr["unanimous_wrong_gold_in_lower_rank"] == {"n": 1, "recovered": 1}, dyn_mr
print("6. multi-rank proposal coverage & headroom metrics ok")


# ---- 7. P1-11 & P1-13: Call validation + model_slot/sampling routing on thicket
cfg_th = S.load_experiment(None, {
    "benchmark": "healthcare",
    "agents": {"n": 2, "thicket": {"members": [{"seed": 11, "sigma": 0.001}, {"seed": 22, "sigma": 0.002}], "decoding": "greedy"}},
    "protocols": ["_test_audit_2r"],
    "aggregators": ["protocol"],
})
app_th = PanelApp(cfg_th)
assert app_th.agent_model(Call("x", 2, "rev:_test_audit_2r:audit", "auditor_A", [], info={"model_slot": "base"})) is None
assert app_th.agent_model(Call("x", 2, "rev:_test_audit_2r:audit", "a1_match1", [], info={"model_slot": "a1"})) == {"seed": 11, "sigma": 0.001}
assert app_th.sampling(Call("x", 2, "rev:_test_audit_2r:audit", "auditor_A", [], info={"sampling": {"temperature": 1.0}})) == {"temperature": 1.0}
assert app_th.sampling(Call("x", 2, "rev:_test_audit_2r:audit", "auditor_A", [])) is None   # helper defaults to model-card, not greedy
print("7. model_slot + sampling override routing ok")


# ---- 8. P0-3: Strict --seed-r0 validation (complete match, partial rejection, opt-in partial, mismatch rejection, --no-save-logs)
td_a, td_b, td_bad = tempfile.mkdtemp(), tempfile.mkdtemp(), tempfile.mkdtemp()
try:
    cfg_a = os.path.join(td_a, "a.yaml")
    cfg_b = os.path.join(td_b, "b.yaml")
    cfg_bad = os.path.join(td_bad, "bad.yaml")
    open(cfg_a, "w").write("benchmark: healthcare\nsample: {n_items: 4, seed: 0}\nagents: {n: 4}\nrounds: 1\nprotocols: [debate]\naggregators: [plurality]\n")
    open(cfg_b, "w").write("benchmark: healthcare\nsample: {n_items: 4, seed: 0}\nagents: {n: 4}\nrounds: 1\nprotocols: [independent]\naggregators: [plurality]\n")
    open(cfg_bad, "w").write("benchmark: healthcare\nsample: {n_items: 6, seed: 0}\nagents: {n: 4}\nrounds: 1\nprotocols: [independent]\naggregators: [plurality]\n")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", cfg_a,
                    "--out-dir", os.path.join(td_a, "out"), "--engine", "fake"], check=True, capture_output=True)
    # Exact match succeeds & strips logs with --no-save-logs
    p_b = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", cfg_b,
                          "--out-dir", os.path.join(td_b, "out"), "--engine", "fake", "--no-save-logs",
                          "--seed-r0", os.path.join(td_a, "out")], check=True, capture_output=True, text=True)
    assert "16 records added (16/16 matched" in p_b.stdout, p_b.stdout
    recs_b = [r for r in M.load_records(os.path.join(td_b, "out"))[0] if r["phase"] == "initial"]
    assert len(recs_b) == 16 and all("messages" not in r and "seeded_from" in r for r in recs_b)
    # Partial source (4 items seeding 6 items) MUST fail without --allow-partial-seed-r0
    p_fail = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", cfg_bad,
                             "--out-dir", os.path.join(td_bad, "out1"), "--engine", "fake",
                             "--seed-r0", os.path.join(td_a, "out")], capture_output=True, text=True)
    assert p_fail.returncode != 0 and "16/24 required" in p_fail.stderr, p_fail.stderr
    # Opt-in --allow-partial-seed-r0 succeeds
    p_opt = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", cfg_bad,
                            "--out-dir", os.path.join(td_bad, "out2"), "--engine", "fake",
                            "--seed-r0", os.path.join(td_a, "out"), "--allow-partial-seed-r0"], check=True, capture_output=True, text=True)
    assert "16 records added (16/24 matched" in p_opt.stdout, p_opt.stdout
    print("8. strict --seed-r0 validation + --allow-partial-seed-r0 + --no-save-logs ok")
finally:
    shutil.rmtree(td_a)
    shutil.rmtree(td_b)
    shutil.rmtree(td_bad)


# ---- 9. Extra checks from Astra 6.3 pass #2: orch _think stripping, sparse ballot preservation, partial-run gating, mismatched top-level label in seed
@register("_test_orch_clean", overwrite=True)
class _OrchCleanProtocol(Protocol):
    needs_think = False
    def calls(self, ctx, r, subphase): return []
    def decide(self, state, history, orch, ctx):
        assert orch is None or "_think" not in orch, "_think leaked into decide() orch!"
        return {"label": "A"}


cfg_oc = S.load_experiment(None, {"benchmark": "healthcare", "agents": {"n": 2}, "rounds": 1,
                                  "protocols": ["_test_orch_clean", "_test_think_reader"], "aggregators": ["protocol", "vote_then_judge"]})
app_oc = PanelApp(cfg_oc)
r_oc = app_oc.runs(1, 1, 0)[0]
app_oc.apply(r_oc, 1, "initial", {"a1": {"label": "A", "_think": "T"}, "a2": {"label": "B", "_think": "T"}})
app_oc.apply(r_oc, 2, "orch:_test_orch_clean", {"orchestrator": {"label": "A", "_think": "ORCH_SECRET"}})
syn = app_oc.synthetic_records(r_oc, 2, "orch:_test_orch_clean")
assert len(syn) == 1 and syn[0]["parsed"] == {"label": "A"}

# Sparse ballot preservation + partial-run bootstrap gating
cfg_sp = S.load_experiment(None, {"benchmark": "healthcare", "agents": {"n": 2}, "rounds": 2,
                                  "protocols": ["debate", {"id": "p_nat", "type": "_test_audit_2r"}],
                                  "aggregators": ["plurality", "protocol"], "primary_aggregator": "protocol"})
items_sp = {"q1#t0": {"run": "q1#t0", "gold": "A", "meta": {}}}
recs_sp = [
    {"key": "q1#t0|1|initial|a1", "run": "q1#t0", "t": 1, "phase": "initial", "agent": "a1", "parsed": {"label": "B"}},
    {"key": "q1#t0|1|initial|a2", "run": "q1#t0", "t": 1, "phase": "initial", "agent": "a2", "parsed": {"label": "B"}},
    {"key": "q1#t0|2|rev:debate|a1", "run": "q1#t0", "t": 2, "phase": "rev:debate", "agent": "a1", "parsed": {"label": "A"}},
    {"key": "q1#t0|2|done:debate|protocol", "run": "q1#t0", "t": 2, "phase": "done:debate", "agent": "protocol", "parsed": {"completed": True}},
    {"key": "q1#t0|3|rev:debate|a1", "run": "q1#t0", "t": 3, "phase": "rev:debate", "agent": "a1", "parsed": {"label": "A"}},
    {"key": "q1#t0|3|rev:debate|a2", "run": "q1#t0", "t": 3, "phase": "rev:debate", "agent": "a2", "parsed": {"label": "A"}},
    # p_nat interrupted before R2 dec: -> only completes R1
    {"key": "q1#t0|2|done:p_nat|protocol", "run": "q1#t0", "t": 2, "phase": "done:p_nat", "agent": "protocol", "parsed": {"completed": True}},
]
drows_sp = M.decision_rows(cfg_sp, recs_sp, items_sp)
r1_deb = [d for d in drows_sp if d["protocol"] == "debate" and d["round"] == 1][0]
assert r1_deb["n_valid"] == 1 and r1_deb["decisions"]["plurality"] == "A", r1_deb   # valid vote preserved!
m_sp = M.compute(cfg_sp, recs_sp, items_sp, n_boot=10)
assert not any("debate - p_nat" in k for k in m_sp["bootstrap"]), m_sp["bootstrap"]  # interrupted p_nat not compared as final!
assert "PARTIAL" in M.to_markdown(m_sp)
# Asymmetric mixed-round PARTIAL check (debate finished 3/3 while 2-round p_nat stalled at 1/2)
cfg_asym = S.load_experiment(None, {"benchmark": "healthcare", "agents": {"n": 2}, "rounds": 3,
                                    "protocols": ["debate", {"id": "p_nat", "type": "_test_audit_2r"}],
                                    "aggregators": ["plurality", "protocol"], "primary_aggregator": "protocol"})
recs_asym = recs_sp + [
    {"key": "q1#t0|4|rev:debate|a1", "run": "q1#t0", "t": 4, "phase": "rev:debate", "agent": "a1", "parsed": {"label": "A"}},
    {"key": "q1#t0|4|rev:debate|a2", "run": "q1#t0", "t": 4, "phase": "rev:debate", "agent": "a2", "parsed": {"label": "A"}},
]
m_asym = M.compute(cfg_asym, recs_asym, items_sp, n_boot=10)
assert m_asym["rounds"] == 3 and m_asym["rounds_per_protocol"] == {"debate": 3, "p_nat": 1}, m_asym["rounds_per_protocol"]
assert not any("debate - p_nat" in k for k in m_asym["bootstrap"]) and "PARTIAL" in M.to_markdown(m_asym)
# Mismatched top-level label vs answers[0] rejected by _seed_round0
from run_panel import _seed_round0
td_mm = tempfile.mkdtemp()
try:
    bad_src = os.path.join(td_mm, "bad.jsonl")
    open(bad_src, "w").write(json.dumps({
        "key": "r1#t0|1|initial|a1", "run": "r1#t0", "t": 1, "phase": "initial", "agent": "a1",
        "parsed": {"label": "A", "rationale": "x", "answers": [{"label": "B", "rationale": "1"}, {"label": "C", "rationale": "2"}]},
    }) + "\n")
    # Missing panel_config.json is rejected unless force_seed=True
    try:
        _seed_round0(bad_src, td_mm, (0, 1), [type("R", (), {"id": "r1#t0"})()], ["a1"],
                     {"benchmark_spec": sp_hc, "multi_initial": {"k": 2}})
        raise SystemExit("missing panel_config.json was not rejected")
    except SystemExit as e:
        assert "panel_config.json not found" in str(e), e
    # Even with force_seed=True, mismatched top-level label vs answers[0] is rejected
    try:
        _seed_round0(bad_src, td_mm, (0, 1), [type("R", (), {"id": "r1#t0"})()], ["a1"],
                     {"benchmark_spec": sp_hc, "multi_initial": {"k": 2}}, force_seed=True)
        raise SystemExit("mismatched label != answers[0] was not rejected")
    except SystemExit as e:
        assert "top-level label" in str(e), e
finally:
    shutil.rmtree(td_mm)
print("9. orch _think strip + sparse ballot preservation + asymmetric PARTIAL + seed label mismatch ok")

print("ALL ADVERSARIAL PROTOCOL PLUGIN TESTS PASSED")
