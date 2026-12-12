"""CPU tests of the GEPA loop (steering_agents/panel/gepa_opt.py, scripts/gepa_panel.py): no model, no API key.
  python tests/gepa_panel_test.py
Needs the gepa package (pip install gepa)."""
import json, os, shutil, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.panel import gepa_opt as G
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
from steering_agents.panel.fake import FakePanelEngine

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
tmp = tempfile.mkdtemp()

# ---- toy grouped benchmark: 60 pairs (vulnerable + safe version of one function)
rows = []
for g in range(60):
    for k, gold in enumerate(["vulnerable", "safe"]):
        rows.append({"id": f"f{g}_{k}", "input": {"code": f"int f{g}() {{ return {k}; }}"}, "gold": gold,
                     "meta": {"group": f"g{g}", "subset": "pairs" if g < 20 else "other"}})
open(os.path.join(tmp, "data.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
bspec = os.path.join(tmp, "toy.yaml")
open(bspec, "w").write(f"name: toy\ndata: {tmp}/data.jsonl\nlabels: [vulnerable, safe]\npositive: vulnerable\ngroup: group\n"
                       "system: Review it.\nuser: '{code}'\n")
base = os.path.join(tmp, "base.yaml")
open(base, "w").write(f"benchmark: {bspec}\nsample: {{n_items: 40, seed: 0, filter: {{meta.subset: pairs}}}}\nagents: {{n: 5}}\n"
                      "rounds: 3\nprotocols: [debate]\naggregators: [majority]\nprimary_aggregator: majority\n")
cfg = S.load_experiment(base)

# ---- split: no test item and no test GROUP in the tuning sets; pairs stay together; balanced gold
test_ids = {it["id"] for it in S.load_items(cfg)[0]}
test_groups = {r["meta"]["group"] for r in rows if r["id"] in test_ids}
train, val, by_id = G.tuning_split(cfg, 20, 10, seed=1, filt={})
assert not (set(train) | set(val)) & test_ids and not set(train) & set(val)
assert not {by_id[i]["meta"]["group"] for i in train + val} & test_groups, "a test pair leaked into tuning"
for part in (train, val):
    gs = [by_id[i]["meta"]["group"] for i in part]
    assert all(gs.count(g) == 2 for g in gs), "a pair was split"
    golds = [by_id[i]["gold"] for i in part]
    assert golds.count("vulnerable") == golds.count("safe")
try:   # the test sample is the whole pairs subset: nothing left, clear error
    G.tuning_split(cfg, 4, 4)
    raise AssertionError("expected an error for an empty tuning pool")
except SystemExit as e:
    assert "tuning.filter" in str(e)
print("split ok")

# ---- revise_template: rendered once with own and peers; validation of the placeholders
tpl = "Earlier: {own}\nOthers:\n{peers}\nFinal answer please."
c2 = S.load_experiment(base, {"prompts": {"revise_template": tpl}, "agents": {"system": "SYS"}})
app = PanelApp(c2)
r = app.runs(1, 1, 0)[0]
app.apply(r, 1, "initial", {a: {"label": "safe", "rationale": "has {peers} in it"} for a in app.agents})
msg = app.calls(r, 2, "rev:debate")[0].messages
assert msg[0]["content"] == "SYS"
u = msg[1]["content"]
assert "Earlier: {\"label\": \"safe\", \"rationale\": \"has {peers} in it\"}" in u, u   # an answer containing {peers} is kept
assert "Agent B: safe." in u and u.endswith(S.answer_instruction(c2["benchmark_spec"])) and "Reconsider" not in u
for bad in ("no placeholders", "{own} only", "{own} {peers} {peers}"):
    try:
        S.load_experiment(base, {"prompts": {"revise_template": bad}})
        raise AssertionError(f"accepted {bad!r}")
    except AssertionError as e:
        if str(e).startswith("accepted"):
            raise
print("revise_template ok")

# ---- gate: placeholders, length, judge; the seed is never rejected; rejected candidates cost no rollout
calls = []
judge = lambda p: (calls.append(p), '{"score": 2, "reason": "lists item keywords"}')[1]
seed = {"system": "Review it.", "revise": "Earlier: {own}\nOthers:\n{peers}\nFinal answer."}
eng = FakePanelEngine(cfg["benchmark_spec"], conform=0.6, invalid=0.0)
n_calls = [0]
orig = eng.stream
def counting(batch, probes=None):
    n_calls[0] += len(batch)
    yield from orig(batch, probes)
eng.stream = counting
ad = G.PanelAdapter(base, "revise", 2, {"system": seed["system"]}, seed, eng, by_id, os.path.join(tmp, "w"), judge, "toy task")
ev = ad.evaluate(val[:4], {"revise": seed["revise"]}, capture_traces=True)   # seed: judged (logged) but not gated
assert n_calls[0] == 4 * 5 * 3 and len(ev.scores) == 4 and all(abs(s * 5 - round(s * 5)) < 1e-9 for s in ev.scores)   # share of 5
ds = ad.make_reflective_dataset({"revise": seed["revise"]}, ev, ["revise"])["revise"]
assert len(ds) == 4 and "Correct answer" in ds[0]["Feedback"] and "Round 2:" in ds[0]["Agents' answers"]
n_calls[0] = 0
for bad, why in (("Earlier: {own}\nFinal.", "exactly once"), (seed["revise"] + " more words", "naturalness judge gave 2"),
                 ("{own} {peers} " + "word " * 400, "too long")):
    ev = ad.evaluate(val[:4], {"revise": bad}, capture_traces=True)
    assert ev.scores == [0.0] * 4 and n_calls[0] == 0, "a rejected candidate was run"
    fb = ad.make_reflective_dataset({"revise": bad}, ev, ["revise"])["revise"]
    assert len(fb) == 1 and why in fb[0]["Feedback"], fb
n = len(calls)
ad.evaluate(val[:2], {"revise": seed["revise"] + " more words"})   # gate decisions are cached
assert len(calls) == n
logged = [json.loads(l) for l in open(os.path.join(tmp, "w", "candidates.jsonl"))]
assert len(logged) == 5 and logged[0]["gate"]["ok"] and not logged[1]["gate"]["ok"]
print("gate ok")

# ---- history for the mutation prompt: the three rejected rewrites above were paired with the seed as their parent
assert len(ad.attempts) == 3 and all(at["rejected"] for at in ad.attempts), ad.attempts
blk = ad.attempts_block()
assert blk.count("rejected before testing") == 3 and "word word" in blk and "Do not repeat them" in blk
assert "<previous_attempts>" in G.reflection_template("system", "Review it.")
print("history ok")

# ---- scoring modes and the contested screen
av = G.PanelAdapter(base, "revise", 2, {"system": seed["system"]}, seed, FakePanelEngine(cfg["benchmark_spec"], conform=0.6, invalid=0.0),
                    by_id, os.path.join(tmp, "wv"), lambda p: '{"score": 5}', "toy task", score_mode="vote")
assert all(x in (0.0, 1.0) for x in av.evaluate(val[:6], {"revise": seed["revise"]}).scores)
a4 = G.PanelAdapter(base, "system", 0, {"revise": seed["revise"]}, seed, FakePanelEngine(cfg["benchmark_spec"], invalid=0.0),
                    by_id, os.path.join(tmp, "w4"), lambda p: '{"score": 5}', "toy task", n_agents=4)
share, cont = G.screen_contested(a4, val, {"system": "Review it."})
assert set(share) == set(val) and all(0 < share[i] < 1 for i in cont) and all(share[i] in (0, 1) for i in val if i not in cont)
assert all(abs(v * 4 - round(v * 4)) < 1e-9 for v in share.values())
d = a4.evaluate(val[:3] + val[:1], {"system": "Review it."}).scores   # GEPA pads short training sets with repeats
assert len(d) == 4 and d[3] == d[0]
print("scoring and screen ok")

# ---- same draws for every candidate: the fake engine is seeded per (item, round, agent) only
a1 = G.PanelAdapter(base, "system", 0, {"revise": seed["revise"]}, seed, FakePanelEngine(cfg["benchmark_spec"], invalid=0.0),
                    by_id, os.path.join(tmp, "w1"), lambda p: '{"score": 5}', "toy task")
s1 = a1.evaluate(val, {"system": "Review it."}).scores
s2 = a1.evaluate(val, {"system": "Review it carefully."}).scores
assert s1 == s2, "the fake engine ignores the prompt, so scores must match under common random numbers"
print("common random numbers ok")

# ---- end to end: the driver on the micro config with the fake engine and fake LMs, then the tuned config runs
wd = os.path.join(tmp, "gepa")
out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gepa_panel.py"), "--config",
                      os.path.join(ROOT, "configs", "gepa", "healthcare_micro.yaml"), "--workdir", wd, "--engine", "fake",
                      "--fake-lms"], capture_output=True, text=True)
assert out.returncode == 0, out.stderr[-3000:]
ARMS = ("single_bare", "single_tuned", "mas_prev_bare", "mas_prev_tuned", "mas_tuned")
for f in ("split.json", "stage_system.json", "stage_revise.json", "summary.md") + tuple(a + "_config.yaml" for a in ARMS):
    assert os.path.exists(os.path.join(wd, f)), f
st = json.load(open(os.path.join(wd, "stage_system.json")))
rv = json.load(open(os.path.join(wd, "stage_revise.json")))
assert rv["texts"]["system"] == st["best_text"] and "{own}" in rv["best_text"]   # stage 2 keeps the tuned system prompt
assert len(st["val_scores"]) >= 1 and st["best_text"]
import yaml
sc =yaml.safe_load(open(os.path.join(wd, "single_tuned_config.yaml")))
assert sc["agents"]["n"] == 4 and sc["rounds"] == 0 and sc["agents"]["system"] == st["best_text"]
assert len({json.loads(l)["items"][0] for l in open(os.path.join(wd, "work_system", "candidates.jsonl"))}) >= 1
prev = yaml.safe_load(open(os.path.join(wd, "mas_prev_tuned_config.yaml")))
assert prev["agents"]["system"] == st["best_text"] and not (prev.get("prompts") or {}).get("revise_template")   # previous debate prompt
assert yaml.safe_load(open(os.path.join(wd, "mas_prev_bare_config.yaml")))["agents"]["system"] == st["seed_text"]
mt = yaml.safe_load(open(os.path.join(wd, "mas_tuned_config.yaml")))
assert mt["prompts"]["revise_template"] == rv["best_text"] and mt["agents"]["system"] == st["best_text"]
sp = json.load(open(os.path.join(wd, "split.json")))
assert sp["screen"] and sp["screen"]["contested"] >= len(sp["train"]) > 0, sp["screen"]   # micro config: contested training items
h_test = {it["id"] for it in S.load_items(S.load_experiment(os.path.join(ROOT, "configs", "panel", "healthcare_r5.yaml")))[0]}
assert not (set(sp["train"]) | set(sp["val"])) & h_test
for c in ARMS:
    od = os.path.join(tmp, "test_" + c)
    extra = ["--rounds", "2"] if c.startswith("mas") else []
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_panel.py"), "--config", os.path.join(wd, c + "_config.yaml"),
                          "--out-dir", od, "--engine", "fake", "--n-items", "6"] + extra, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    assert json.load(open(os.path.join(od, "metrics.json")))["agents"] == (4 if c.startswith("single") else 5)
out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "panel_dynamics.py")] +
                     [os.path.join(tmp, "test_" + c) for c in ARMS if c.startswith("mas")], capture_output=True, text=True)
assert out.returncode == 0 and "lone dissenter" in out.stdout, out.stderr
# restart resumes: finished stages are reused, no new work
out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "gepa_panel.py"), "--config",
                      os.path.join(ROOT, "configs", "gepa", "healthcare_micro.yaml"), "--workdir", wd, "--engine", "fake",
                      "--fake-lms"], capture_output=True, text=True)
assert out.returncode == 0 and out.stdout.count("done earlier") == 2, out.stdout[-2000:]
print("end to end ok")
shutil.rmtree(tmp)
print("all GEPA tests passed")
