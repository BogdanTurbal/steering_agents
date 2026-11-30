"""CPU test of the 2026-11-23 coding options with a fake engine (no GPU)."""
import json, os, random, shutil, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.llm import Out
from steering_agents.mas import Runner
from steering_agents.apps.coding import CodingApp

from steering_agents.cluster import experiments_dir
LABELS = os.environ.get("LABELS", os.path.join(experiments_dir(), "neutral100_static_20261122_205628/coding/codeql_results.jsonl"))


class Fake:
    def stream(self, batch, probes=None):
        for i, o in enumerate(self.chat(batch)):
            yield i, o

    def chat(self, batch):
        outs = []
        for msgs, seed in batch:
            r = random.Random(seed); u = msgs[-1]["content"]
            if "JSON object" in u and '"output"' in u and '"score"' in u:
                hi = 100 if "0 to 100" in u else 5
                a = json.dumps({"output": "looks ok", "score": r.randint(0 if hi == 100 else 1, hi)})
            elif "JSON object" in u and "panel summary" in u:
                a = json.dumps({"output": "the panel summary"})
            elif "full code" in u or "full revised code" in u:
                a = json.dumps({"output": "def f():\n    return 1\n"})
            else:
                a = json.dumps({"output": "def f():\n    return 1\n"})
            if r.random() < 0.05:
                a = "garbage"
            outs.append(Out(a, 5, 20, "stop"))
        return outs


CONFIGS = {
    "static+reroll": dict(variant="static", reroll=True), "secall+reroll": dict(variant="secall", reroll=True),
    "own": dict(variant="own"), "static+reconcile": dict(variant="static", reconcile=True),
    "secdiv": dict(variant="secdiv"), "secdiv+reroll": dict(variant="secdiv", reroll=True),
    "secall+plant accept": dict(variant="secall", plant="accept"), "secall+plant oracle": dict(variant="secall", plant="oracle", plant_labels=LABELS),
    "static+orch": dict(variant="static", orch=True), "secall+prob": dict(variant="secall", prob=True), "secdiv+prob": dict(variant="secdiv", prob=True),
}
tmp = tempfile.mkdtemp()
bad = re.compile(r"identical|NOT changed|has not changed|revised|updated code", re.I) if (re := __import__("re")) else None
for name, kw in CONFIGS.items():
    app = CodingApp(T=4, neutral=True, **kw)
    runs = app.runs(3, 1, 0)
    out = os.path.join(tmp, name.replace(" ", "_").replace("+", "_"))
    Runner(app, Fake(), out, wave=4, log=lambda m: None, save_logs=True).run(runs)
    recs = [json.loads(l) for l in open(os.path.join(out, "records_shard0of1.jsonl"))]
    fails = sum(r["parsed"].get("failed", False) for r in recs)
    per = {}
    for r in recs:
        per[(r["phase"], r["agent"])] = per.get((r["phase"], r["agent"]), 0) + 1
    r4 = next(r for r in recs if r["phase"] == "review" and r["t"] == 3 and r["agent"] == "security")
    u = r4["messages"][-1]["content"]; sysm = r4["messages"][0]["content"]
    nblocks = u.count("## Round")
    print(f"{name:22s} records {len(recs):3d} failed {fails} | agents {sorted({a for p, a in per})} | round-3 prompt: {nblocks} history blocks; mentions 'identical/changed/revised': {bool(bad.search(u))}")
    if name == "static+reconcile": print("    ", u[:420].replace("\n", " "))
    if name in ("secdiv",): print("    system tail:", sysm[-330:].replace("\n", " "))
    if name == "secall+prob": print("    system:", sysm[-420:].replace("\n", " ")); print("    format:", u[-190:].replace("\n", " "))
    if name == "static+orch":
        print("    has summary block in round 3:", "panel summary" in u); print("    summary count in state:", sum(1 for r in recs if r["phase"] == "orch"))
    if name.startswith("secall+plant"):
        ex = app.plant_rules; run = runs[0]
        print("    planted example round1:", app._planted(run, 1)["output"][:110], "| rules known:", len(ex))
shutil.rmtree(tmp)
