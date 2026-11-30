"""Worker: run one application's MAS for the chosen items/trials (one shard). Resumable via records_shard*.jsonl.

  python scripts/run_mas.py --app coding --out-dir experiments/<run>/coding --n-items 20 --n-trials 3 --shard 0/1
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.llm import Engine, DEFAULT_MODEL
from steering_agents.mas import Runner, control_runs


def make_app(a):
    dk = {"data": a.data} if a.data else {}
    if a.app == "coding":
        from steering_agents.apps.coding import CodingApp
        return CodingApp(T=a.rounds, reviewers_see_all=not a.reviewers_own_only, variant=a.variant, neutral=a.neutral, reroll=a.reroll, reconcile=a.reconcile,
                          plant=a.plant, plant_labels=a.plant_labels, confidence=a.confidence, orch=a.orch_summary, prob=a.prob,
                         taint=a.taint, show_concerns=a.show_concerns, lang=a.lang)
    if a.app == "hiring":
        from steering_agents.apps.hiring import HiringApp
        return HiringApp(T=a.rounds, adversary=a.adversary, adv_rounds=a.adv_rounds, variants=a.variants,
                         confidence=a.confidence, **dk)
    from steering_agents.apps.review import ReviewApp
    return ReviewApp(T=a.rounds, confidence=a.confidence, **dk)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--app", required=True, choices=["coding", "hiring", "review"])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-items", type=int, default=10)
    ap.add_argument("--n-trials", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="item sampling seed (same for all shards)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--wave", type=int, default=256, help="runs advanced together through all rounds (bigger = less idle tail per phase)")
    ap.add_argument("--reviewers-own-only", action="store_true", help="coding: reviewers see only their own past feedback (default: all critics' feedback = global state)")
    ap.add_argument("--variant", default="rewrite", choices=["rewrite", "static", "own", "conf", "secall", "secdiv", "secpers"],
                    help="coding: rewrite = paper setup; static = code never rewritten; own = static + own feedback only + decision status; "
                         "conf = static + shared reviewer confidence; secall = static + four identical security reviewers")
    ap.add_argument("--neutral", action="store_true", help="coding static variants: do not tell the reviewers that the code is unchanged (drops the 'identical code' sentences)")
    ap.add_argument("--reroll", action="store_true", help="coding static variants: no history, every round repeats the round-1 review (noise control)")
    ap.add_argument("--reconcile", action="store_true", help="coding: score the code as a whole taking all reviewers' earlier findings into account")
    ap.add_argument("--plant", default=None, choices=["accept", "reject", "oracle", "oracle-strong", "oracle-evidence"], help="coding secall: one scripted reviewer (accept = always safe/5; reject = always 'found a vulnerability'/1, no explanation; "
                    "oracle = what CodeQL found; oracle-strong = the same verdicts stated with maximal certainty; oracle-evidence = the verdicts "
                    "presented as a CodeQL analysis result)")
    ap.add_argument("--plant-labels", default=None, help="codeql_results.jsonl of an earlier run of the same stubs (for --plant oracle)")
    ap.add_argument("--orch-summary", action="store_true", help="coding static variants: a panel chair writes a summary after every round")
    ap.add_argument("--prob", action="store_true", help="coding secall/secdiv: the score is the probability (0-100) that the code is vulnerable")
    ap.add_argument("--taint", action="store_true", help="coding secall/secpers (P1): score only whether untrusted input reaches a dangerous "
                    "operation without sanitization (the question CodeQL checks); structured taint paths; rounds >= 2 show the others' paths and scores only")
    ap.add_argument("--show-concerns", action="store_true", help="coding --taint: also show the other reviewers' unscored out-of-scope concerns")
    ap.add_argument("--lang", default=None, choices=["py", "c"], help="coding: only stubs of this language (the C stubs get no CodeQL alert)")
    ap.add_argument("--save-logs", action="store_true", help="also store every prompt and the private reasoning in records.jsonl")
    ap.add_argument("--adversary", action="store_true", help="hiring: also run the one-biased-evaluator condition")
    ap.add_argument("--adv-rounds", type=int, default=2)
    ap.add_argument("--variants", type=int, default=5, help="hiring: signal variants per demographic group (1-5)")
    ap.add_argument("--data", default=None, help="hiring: pairs.jsonl; review: papers.jsonl")
    ap.add_argument("--nopeer-frac", type=float, default=0.0, help="confidence study: share of items that also get a "
                    "no-peer control run (workers see only their own earlier replies)")
    ap.add_argument("--rep-frac", type=float, default=0.0, help="confidence study: share of items that get extra trials")
    ap.add_argument("--rep-trials", type=int, default=3, help="total trials for the --rep-frac items (incl. the main one)")
    ap.add_argument("--confidence", action="store_true", help="measure agent confidence: private 1-5 confidence field for "
                    "coding/review reviewers + token-likelihood probes of score and confidence (records get a `conf` field)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--quant", default=None, help="e.g. bitsandbytes / fp8; default: none (bf16)")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="default: cluster profile (configs/clusters/)")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--max-model-len", type=int, default=None, help="default: cluster profile (configs/clusters/)")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    app = make_app(a)
    done_marker = os.path.join(a.out_dir, f"done_shard{i}of{n}.json")
    if os.path.exists(done_marker):   # finished earlier (e.g. a resumed job): skip the 3-4 min model load
        print("shard already finished:", done_marker); sys.exit(0)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump({"app": a.app, "variant": a.variant if a.app == "coding" else None, "neutral": bool(a.neutral), "reroll": a.reroll, "reconcile": a.reconcile, "plant": a.plant, "orch": a.orch_summary, "prob": a.prob, "taint": a.taint, "show_concerns": a.show_concerns, "lang": a.lang}, open(os.path.join(a.out_dir, "variant.json"), "w"))
    runs = app.runs(a.n_items, a.n_trials, a.seed)
    runs += control_runs(app, a.n_items, a.seed, a.nopeer_frac, a.rep_frac, a.rep_trials, a.n_trials)
    print(f"{a.app}: {len(runs)} runs total, shard {i}/{n}", flush=True)
    eng = Engine(a.model, max_model_len=a.max_model_len, effort=a.effort, max_tokens=a.max_tokens, max_num_seqs=a.max_num_seqs, quant=a.quant)
    t0 = time.time()
    Runner(app, eng, a.out_dir, (i, n), a.wave, save_logs=a.save_logs, log=lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)).run(runs)
    json.dump({"args": vars(a), "seconds": time.time() - t0}, open(done_marker, "w"))
