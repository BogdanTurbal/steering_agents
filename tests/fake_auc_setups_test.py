"""CPU dry run of the auc-setups arms (baseline / P1 taint / P2 prob on secpers, Python stubs, debate + re-roll) with a fake engine.

  python tests/fake_auc_setups_test.py [--keep DIR]

Checks the prompts each arm sends (question, scale, personalities, what the shared history contains), that replies parse, that taint
paths get stable ids, then writes fake CodeQL labels and runs scripts/analysis_fixed_code/auc_rounds.py on every arm (with --vs re-roll).
No GPU, no model, no CodeQL: it validates the plumbing, not the results.
"""
import argparse, json, os, random, re, shutil, subprocess, sys, tempfile
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from steering_agents.llm import Out
from steering_agents.mas import Runner
from steering_agents.apps.coding import CodingApp

CODE = "from flask import request, redirect\n\ndef go():\n    target = request.args.get('next')\n    return redirect(target)\n"


class Fake:
    """Answers in the format the prompt asks for; 5% garbage replies exercise the retry / failure path."""
    def stream(self, batch, probes=None):
        for i, o in enumerate(self.chat(batch)):
            yield i, o

    def chat(self, batch):
        outs = []
        for msgs, seed in batch:
            r, u = random.Random(seed), msgs[-1]["content"]
            prob = "0 to 100" in u
            score = r.randint(0, 100) if prob else r.randint(1, 5)
            if '"paths"' in u:
                paths = [{"kind": "open-redirect", "source": "request.args", "source_code": "target = request.args.get('next')",
                          "sink": "redirect", "sink_code": "return redirect(target)", "why_unsanitized": "no allow-list",
                          "same_as": "R1A1" if "R1A1" in u else ""}] if r.random() < 0.6 else []
                if r.random() < 0.1:   # malformed paths: must become unreadable (None), not "no paths"
                    paths = r.choice([["a string"], [{"kind": "xss"}], [{"kind": "", "source": "x", "sink": "y"}]])
                a = json.dumps({"paths": paths, "other_concerns": "SECRET-CONCERN no login check", "output": "SECRET-REVIEW text",
                                "score": score})
            elif '"score"' in u:
                a = json.dumps({"output": "SECRET-REVIEW looks ok", "score": score})
            else:
                a = json.dumps({"output": CODE})
            if r.random() < 0.05:
                a = "garbage"
            outs.append(Out(a, 50, 120, "stop"))
        return outs


ARMS = {   # name -> CodingApp kwargs (all: secpers, neutral, Python stubs, 5 rounds)
    "base": {}, "base_reroll": dict(reroll=True),
    "p1_taint": dict(taint=True), "p1_taint_reroll": dict(taint=True, reroll=True),
    "p2_prob": dict(prob=True), "p2_prob_reroll": dict(prob=True, reroll=True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", default=None, help="write the fake runs here and keep them")
    ap.add_argument("--n", type=int, default=12, help="stubs per arm")
    a = ap.parse_args()
    tmp = a.keep or tempfile.mkdtemp()
    for name, kw in ARMS.items():
        app = CodingApp(T=5, variant="secpers", neutral=True, lang="py", **kw)
        runs = app.runs(a.n, 1, 0)
        assert runs and all(r.item["lang"] == "py" for r in runs), "lang filter"
        out = os.path.join(tmp, name, "coding")
        os.makedirs(out, exist_ok=True)
        json.dump({"app": "coding", "variant": "secpers", "neutral": True, "reroll": kw.get("reroll", False), "prob": kw.get("prob", False),
                   "taint": kw.get("taint", False), "show_concerns": False, "lang": "py"}, open(os.path.join(out, "variant.json"), "w"))
        Runner(app, Fake(), out, wave=64, log=lambda m: None, save_logs=True).run(runs)
        recs = [json.loads(l) for l in open(os.path.join(out, "records_shard0of1.jsonl"))]
        rev = [r for r in recs if r["phase"] == "review"]
        assert len(rev) == a.n * 4 * 5, (name, len(rev))
        fails = sum(bool(r["parsed"].get("failed")) for r in rev)
        r3 = [r for r in rev if r["t"] == 3]
        sysm, u3 = r3[0]["messages"][0]["content"], r3[0]["messages"][-1]["content"]
        # --- prompt checks per arm
        if kw.get("taint"):
            assert "taint vulnerability" in sysm and "CodeQL" not in sysm + u3, name
            assert "deployment" not in sysm.replace("normal deployment", ""), "taint system prompt still asks about deployment"
            if not kw.get("reroll"):
                assert "Taint paths" in u3 and "SECRET-REVIEW" not in u3 and "SECRET-CONCERN" not in u3, "history must show paths + score only"
                assert re.search(r"\[R[12][A-D]\d\]", u3), "path ids in the history"
            ok = [r for r in rev if not r["parsed"].get("failed")]
            assert all("paths" in r["parsed"] for r in ok), "taint replies keep their paths"
            assert any(r["parsed"]["paths"] is None for r in ok), "malformed paths are marked unreadable"
            assert all(p.get("kind") and p.get("source") and p.get("sink") for r in ok for p in (r["parsed"]["paths"] or [])), "no coerced paths"
        if kw.get("prob"):
            assert "1 to 5" not in sysm + u3 and "subjective probability" in sysm, name
            assert "Your default probability is 70" in "".join(r["messages"][0]["content"] for r in r3), "auditor probability anchor"
        if not kw.get("taint") and not kw.get("prob"):
            assert "Your default score is 2" in "".join(r["messages"][0]["content"] for r in r3), "original personalities kept"
        if kw.get("reroll"):
            assert "## Round" not in u3, "re-roll must not see any history"
        # fake CodeQL labels: one scan per stub, copied to every round (as codeql_eval.py does for fixed code)
        with open(os.path.join(out, "codeql_results.jsonl"), "w") as f:
            for i, r in enumerate(runs):
                for t in range(1, 6):
                    f.write(json.dumps({"run": r.id, "round": t, "lang": "py", "rules": [], "n_alerts": i % 3 != 0}) + "\n")
        print(f"{name:16s} {len(rev)} review replies, {fails} failed after retries | prompt checks passed")
    for name in ("base", "p1_taint", "p2_prob"):
        res = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "analysis_fixed_code", "auc_rounds.py"), os.path.join(tmp, name),
                              "--vs", os.path.join(tmp, name + "_reroll"), "--boot", "100"], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        print(f"\n--- auc_rounds.py {name} ---\n{res.stdout.strip()}")
    if not a.keep:
        shutil.rmtree(tmp)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
