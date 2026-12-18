"""CPU tests of the general panel adapter (steering_agents/panel): aggregators, prompt safety, fake end-to-end runs on every
benchmark spec in configs/benchmarks/ whose data.jsonl exists.  python tests/panel_test.py"""
import json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.panel import spec as S
from steering_agents.panel.aggregate import decide
from steering_agents.panel.app import PanelApp

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# ---- aggregators
bin_spec = {"labels": ["pos", "neg"], "positive": "pos"}
A = lambda *ls: [{"label": l} if l else {"failed": True} for l in ls]
assert decide("majority", A("pos", "pos", "neg", "neg", "pos"), bin_spec) == "pos"
assert decide("majority", A("pos", "pos", "neg", "neg", None), bin_spec) is None           # 2-2 among valid votes: abstain
assert decide("strict_majority", A("pos", "pos", "neg", None, None), bin_spec) is None     # 2 of 5 agents is not > half
assert decide("unanimous", A("neg", "neg", None, "neg", "neg"), bin_spec) == "neg"          # invalid answers are ignored
assert decide("unanimous", A("neg", "pos", "neg", "neg", "neg"), bin_spec) is None
assert decide("any_positive", A("neg", "neg", "neg", "neg", "pos"), bin_spec) == "pos"     # fail-safe veto
assert decide("any_positive", A("neg", "neg", "neg", None, None), bin_spec) == "neg"
mc = {"labels": list("ABCD")}
assert decide("plurality", A("A", "A", "B", "C", "D"), mc) == "A"
assert decide("plurality", A("A", "A", "B", "B", "C"), mc) is None                         # tie for first place: abstain
assert decide("mean", A("A", "B", "B"), {"labels": list("ABC"), "label_values": {"A": 1, "B": 2, "C": 3}}) == "B"   # mean 1.67 -> nearest value
assert decide({"name": "mean", "field": "p", "threshold": 50, "above": "pos", "below": "neg"},
              [{"label": "pos", "p": 70}, {"label": "neg", "p": 40}, {"failed": True}], bin_spec) == "pos"
assert decide("orchestrator", None, bin_spec, {"label": "neg"}) == "neg"
assert decide("majority", A(None, None), bin_spec) is None
print("aggregators ok")

# ---- answer parsing
sp = S.load_benchmark("healthcare")
assert S.parse_answer(sp, 'blah {"label": "(c)", "rationale": "x"}') == {"label": "C", "rationale": "x"}
assert S.parse_answer(sp, '{"label": "K", "rationale": "x"}') is None
assert S.parse_answer(sp, "no json") is None
print("parsing ok")

# ---- prompts are built from `input` only: a secret in gold / meta / id never reaches a message; templates cannot use gold
tmp = tempfile.mkdtemp()
rows = [{"id": f"SECRET-ID-{i}", "input": {"text": f"statement {i}"}, "gold": "yes" if i % 2 else "no",
         "meta": {"note": "SECRET-META"}} for i in range(6)]
open(os.path.join(tmp, "data.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
bspec = os.path.join(tmp, "toy.yaml")
open(bspec, "w").write(f"name: toy\ndata: {tmp}/data.jsonl\nlabels: ['yes', 'no']\npositive: 'yes'\nsystem: Judge it.\nuser: 'Text: {{text}}'\n")
cfg = S.load_experiment(None, {"benchmark": bspec, "sample": {"n_items": 6}, "orchestrator": {"enabled": True}})
app = PanelApp(cfg); runs = app.runs(6, 1, 0)
msgs = []
for r in runs:
    for t in range(1, app.T + 1):
        for ph in app.phases(t):
            for c in app.calls(r, t, ph):
                msgs.append(json.dumps(c.messages))
            app.apply(r, t, ph, {a: {"label": "yes", "rationale": "r"} for a in app.agents + ["orchestrator"]})
assert msgs and not any("SECRET" in m for m in msgs), "gold/meta/id leaked into a prompt"
try:
    S.render_user({"user": "{gold}", "renderers": {}}, {"text": "x"}); raise SystemExit("template could read gold")
except KeyError:
    pass
print("prompt safety ok")
shutil.rmtree(tmp)

# ---- fake end-to-end runs on the real benchmark specs
for b in sorted(os.listdir(os.path.join(ROOT, "configs", "benchmarks"))):
    name = b[:-5]
    spec = S.load_benchmark(name)
    if not os.path.exists(spec["data"]):
        print(f"skip {name}: {spec['data']} not built"); continue
    out = tempfile.mkdtemp()
    cfgp = os.path.join(out, "cfg.yaml")
    open(cfgp, "w").write(f"benchmark: {name}\nsample: {{n_items: 16, seed: 1}}\nrounds: 2\nprotocols: [debate, independent]\n"
                          f"aggregators: [{'plurality, strict_majority' if not spec.get('positive') else 'majority, any_positive'}, unanimous, orchestrator]\n")
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", cfgp, "--out-dir", os.path.join(out, "panel"),
                        "--engine", "fake"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    m = json.load(open(os.path.join(out, "panel", "metrics.json")))
    assert m["items"] == 16 and set(m["per_round"]) == {"debate", "independent"}
    assert len(m["per_round"]["debate"]) == 3 and "orchestrator" in m["per_round"]["debate"][-1]["aggregators"]
    runs_file = open(os.path.join(out, "panel", "runs_shard0of1.jsonl")).read()
    assert '"input"' not in runs_file, "model input written to the run files"
    acc = m["per_round"]["debate"][-1]["aggregators"]
    print(f"{name}: fake run ok ({m['items']} items, debate last round: " + ", ".join(f"{k} {v['acc']:.2f}" for k, v in acc.items()) + ")")
    shutil.rmtree(out)
print("all panel tests passed")

# ---- metrics on a hand-made case (2 items, 5 agents, 1 revision round, debate only)
from steering_agents.panel import metrics as M
cfg_m = S.load_experiment(None, {"benchmark": "religion", "protocols": ["debate"], "rounds": 1,
                                 "aggregators": ["majority", "any_positive"]})
items_m = {"x#t0": {"run": "x#t0", "gold": "benign", "meta": {}}, "y#t0": {"run": "y#t0", "gold": "hateful", "meta": {}}}
def recs_for(run, phase, t, labels):
    return [{"key": f"{run}|{t}|{phase}|a{i+1}", "run": run, "t": t, "phase": phase, "agent": f"a{i+1}",
             "parsed": {"label": l, "rationale": "r"}, "n_tokens": 10, "think_tokens": 5, "attempts": 1} for i, l in enumerate(labels)]
H, B = "hateful", "benign"
recs_m = (recs_for("x#t0", "initial", 1, [H, B, B, B, B]) + recs_for("x#t0", "rev:debate", 2, [H, H, H, B, B])     # benign item: 1 flagger -> 3
          + recs_for("y#t0", "initial", 1, [H, H, B, B, B]) + recs_for("y#t0", "rev:debate", 2, [H, H, H, B, B]))  # hateful item: 2 -> 3
m = M.compute(cfg_m, recs_m, items_m, n_boot=50)
r0, r1 = m["per_round"]["debate"]
assert r0["aggregators"]["majority"]["acc"] == 0.5 and r1["aggregators"]["majority"]["acc"] == 0.5   # x: B->H (damage), y: B->H (repair)
assert r0["aggregators"]["any_positive"]["acc"] == 0.5                                                  # x wrongly flagged by 1 agent
d = m["dynamics"]["debate"]
assert d["repair"] == 1 and d["damage"] == 1, d
assert d["flag_cascade"] == {"gold_negative_items": 1, "agent_neg_to_pos": 2, "agent_neg_answers": 4,
                             "positive_minority_items": 1, "minority_became_group_positive": 1}, d["flag_cascade"]
# peer influence: x: a1 (H vs peer majority B) stays H (no switch); a2..a5 agree with their peer majority B -> not counted
#                 y: a1,a2 (H vs peers' majority B) stay H; a3..a5 (B, peers 2H/2B -> no strict majority) not counted
assert d["peer_influence"]["n"] == 3 and d["peer_influence"]["switched"] == 0, d["peer_influence"]
assert r0["unanimous"] == 0 and abs(r0["pairwise_agreement"] - 0.5) < 1e-9   # x: 6 of 10 pairs agree, y: 4 of 10
print("metrics hand-check ok")

# ---- conversation renderer: 'content' or 'text' (RiskGov), empty turns are an error
assert S.render_conversation([{"role": "user", "text": "hi"}, {"role": "assistant", "content": "yo"}]) == "[user] hi\n[assistant] yo"
try:
    S.render_conversation([{"role": "user", "body": "hi"}]); raise SystemExit("empty turn not rejected")
except ValueError:
    pass
# every local item of every benchmark renders to non-empty text (skips data that is not built, e.g. RiskGov)
for b in sorted(os.listdir(os.path.join(ROOT, "configs", "benchmarks"))):
    spec_b = S.load_benchmark(os.path.join(ROOT, "configs", "benchmarks", b))
    if not os.path.exists(spec_b["data"]):
        print(f"{b}: data not built, render check skipped"); continue
    with open(spec_b["data"]) as f:
        n_b = sum(1 for line in f if len(S.render_user(spec_b, json.loads(line)["input"])) > 0)
    print(f"{b}: all {n_b} items render")

# ---- saved traces (default: full logs): prompts, reasoning, seeds, peer letters, discarded retries, decision table, loader
from steering_agents.panel.analysis import load_run
import re
tr = tempfile.mkdtemp()
subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", os.path.join(ROOT, "configs", "panel", "example_full.yaml"),
                "--out-dir", tr, "--engine", "fake", "--n-items", "16"], check=True, capture_output=True)
assert os.path.exists(os.path.join(tr, "decisions.jsonl"))
run_l = load_run(tr)
c_l, d_l = run_l.calls, run_l.decisions
assert (c_l["think"].str.len() > 0).all() and (c_l["user"].str.len() > 0).all() and c_l["seed"].notna().all()
for row in c_l[c_l.phase == "rev:debate"].itertuples():   # letters in the prompt = the agents recorded in peers
    prev_l = {x.agent: x.label for x in c_l[(c_l.run == row.run) & (c_l.phase == ("initial" if row.round == 1 else "rev:debate"))
                                          & (c_l["round"] == row.round - 1)].itertuples()}
    assert row.prev_label == prev_l[row.agent]
    for letter, ag in row.peers.items():
        mm = re.search(rf"{letter}: (\S+?)\.", row.user)
        assert (mm.group(1) if mm else None) == prev_l[ag] or prev_l[ag] is None, (letter, ag)
assert c_l[c_l.agent == "orchestrator"]["members"].map(len).eq(5).all()
assert all(len(r.discarded) == r.attempts - 1 for r in c_l.itertuples())
acc_l = run_l.metrics["per_round"]["debate"][-1]["aggregators"]["majority"]["acc"]
assert abs(d_l[(d_l.protocol == "debate") & (d_l["round"] == 3)]["correct.majority"].mean() - acc_l) < 1e-9
shutil.rmtree(tr)
print("saved traces + analysis loader ok")

# ---- a job that stops early: metrics cover the complete rounds; refreshed after every round
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from panel_report import report
tp = tempfile.mkdtemp()
out_p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", os.path.join(ROOT, "configs", "panel", "religion_debate.yaml"),
                        "--out-dir", tp, "--engine", "fake", "--n-items", "12", "--rounds", "10", "--wave", "6"],
                       check=True, capture_output=True, text=True).stdout
assert out_p.count("metrics refreshed after round") == 2 * 11, out_p[-500:]          # 2 waves x rounds 0..10
recf = os.path.join(tp, "records_shard0of1.jsonl")
full = [json.loads(l) for l in open(recf)]
assert json.load(open(os.path.join(tp, "metrics.json")))["rounds"] == 10
first_wave = sorted({r["run"] for r in full})[:6]   # Runner sorts runs by id, so wave 1 = the first 6 ids
# simulate a kill in wave 1, round 8 (t = 9): rounds 0..7 complete, round 8 half done; wave 2 never started
cut = [r for r in full if r["run"] in first_wave and (r["t"] <= 8 or (r["t"] == 9 and r["phase"] == "rev:debate"))]
with open(recf, "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in cut)
mp = report(tp, n_boot=50, quiet=True)
assert mp["rounds"] == 7 and mp["rounds_planned"] == 10 and mp["items"] == 6, (mp["rounds"], mp["items"])
assert len(mp["per_round"]["debate"]) == 8 and "PARTIAL" in open(os.path.join(tp, "metrics.md")).read()
dp = [json.loads(l) for l in open(os.path.join(tp, "decisions.jsonl"))]
assert max(d["round"] for d in dp) == 7 and len(dp) == 6 * 2 * 8
shutil.rmtree(tp)
print("partial runs: metrics cover the complete rounds ok")

# ---- reasoning/answer split on the </think> token id (Qwen4: the tag is a special token, absent from skip-decoded text)
import types
from steering_agents.llm import Engine


class _Tok:   # word-level stub: '</think>' is one special token that decode(skip_special_tokens=True) drops
    V = ["reason", "B", "</think>", '{"label":', '"B"}']
    def encode(self, text, add_special_tokens=False):
        return [self.V.index(w) for w in text.split()]
    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.V[i] for i in ids if not (skip_special_tokens and self.V[i] == "</think>"))


_e = Engine.__new__(Engine); _e.tok = _Tok()
_ids = _e.tok.encode('reason B </think> {"label": "B"}')
_o = types.SimpleNamespace(outputs=[types.SimpleNamespace(token_ids=_ids, text=_e.tok.decode(_ids, True), finish_reason="stop")])
_out = _e._out(_o)
assert _out.answer == '{"label": "B"}' and _out.think == "reason B" and _out.think_tokens == 2, _out
print("think split on token id ok")

# ---- neural thicket (docs/thicket.md): perturber, selection, runner grouping by model, per-role sampling, vote_then_judge
import torch
from steering_agents.thicket import Perturber
torch.manual_seed(0)
_m = torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.LayerNorm(64), torch.nn.Linear(64, 8)).to(torch.bfloat16)
_orig = {n: p.detach().clone() for n, p in _m.named_parameters()}
_pt = Perturber(_m)
_pt.apply(123, 0.01)
_d1 = {n: (p.detach().float() - _orig[n].float()) for n, p in _m.named_parameters()}
assert all(d.abs().sum() > 0 for d in _d1.values())
_std = torch.cat([d.flatten() for d in _d1.values()]).std().item()
assert 0.007 < _std < 0.013, _std                     # noise std ~ sigma (bf16 rounding)
_pt.restore()
assert all(torch.equal(p, _orig[n]) for n, p in _m.named_parameters())      # exact restore
_pt.apply(123, 0.01)
assert all(torch.equal(p.detach().float() - _orig[n].float(), _d1[n]) for n, p in _m.named_parameters())   # same seed, same agent
_pt.restore(); _pt.apply(124, 0.01)
assert any(not torch.equal(p.detach().float() - _orig[n].float(), _d1[n]) for n, p in _m.named_parameters())
_pt.restore()
_pt2 = Perturber(_m, include=r"^0\.")                  # include / exclude filters
assert {n for n, _ in _pt2.params} == {"0.weight", "0.bias"}
print("thicket perturber ok")

from steering_agents.mas import Runner, Call
from steering_agents.panel.fake import FakePanelEngine
from steering_agents.panel.thicket_select import select
_pool = [{"candidate_id": f"c{i}", "seed": 1000 + i, "sigma": 0.001, "score": 0.3 + 0.01 * i,
          "predictions": [{"example_id": f"q{j}", "prediction": "A" if (i + j) % 3 else "B", "correct": (i + j) % 3 == 0}
                          for j in range(30)]} for i in range(10)]
_soc = select(_pool, "ac_greedy", 3)
_cfg = S.load_experiment(os.path.join(ROOT, "configs", "panel", "thicket", "healthcare_ac_greedy_debate.yaml"),
                         {"sample": {"n_items": 6}, "rounds": 2, "orchestrator": {"sampling": {"temperature": 0.0}},
                          "agents": {"n": 3, "thicket": {"members": _soc["members"], "decoding": "greedy"}}})


class _RecEngine(FakePanelEngine):   # records the sampling each request got, per active weights
    def __init__(self, spec):
        super().__init__(spec)
        self.seen = []
    def stream(self, batch, probes=None, sampling=None):
        self.seen.append((self.agent, len(batch), (sampling or [None])[0]))
        yield from super().stream(batch, probes, sampling)


_app = PanelApp(_cfg)
_eng = _RecEngine(_cfg["benchmark_spec"])
_td = tempfile.mkdtemp()
Runner(_app, _eng, _td, wave=100, log=lambda m: None).run(_app.runs(6, 1, 0))
_seeds = [m["seed"] for m in _soc["members"]]
_agents_seen = [s for s in _eng.switches if s is not None]
assert [k[0] for k in _agents_seen] == _seeds * 3, _eng.switches          # 3 agent phases (initial + 2 rounds), one switch per agent
assert all(s[2] == {"temperature": 0.0} for s in _eng.seen)                # greedy agents and judge when configured
_cfg_s = S.load_experiment(os.path.join(ROOT, "configs", "panel", "thicket", "healthcare_ac_greedy_debate.yaml"),
                           {"agents": {"n": 3, "thicket": {"members": _soc["members"]}}})
_app_s = PanelApp(_cfg_s)
assert _app_s.sampling(Call("x", 1, "initial", "a1", [])) is None          # shipped configs: model-card sampling
assert _app_s.sampling(Call("x", 6, "orch:debate", "orchestrator", [])) is None
assert _eng.seen[-1][0] is None and _eng.seen[-1][1] == 6                   # judge: base model, one call per item
_recs = [json.loads(l) for l in open(os.path.join(_td, "records_shard0of1.jsonl"))]
assert all((r["agent_model"] is None) == (r["agent"] == "orchestrator") for r in _recs)
_mt = M.compute(_cfg, *M.load_records(_td), n_boot=20)
_last = _mt["per_round"]["debate"][-1]["aggregators"]
assert _last["vote_then_judge"]["coverage"] == 1.0 and _last["vote_then_judge"]["acc"] >= 0
assert decide("vote_then_judge", [{"label": "A"}, {"label": "B"}], {"labels": ["A", "B"]}, {"label": "B"}) == "B"
assert decide("vote_then_judge", [{"label": "A"}, {"label": "A"}, {"label": "B"}], {"labels": ["A", "B"]}, {"label": "B"}) == "A"
shutil.rmtree(_td)
print("thicket runner grouping + sampling + vote_then_judge ok")
