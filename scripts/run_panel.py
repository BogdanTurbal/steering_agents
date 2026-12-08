"""Worker: run a multi-agent panel on a benchmark (one shard), then write its metrics. Resumable via records_shard*.jsonl.

  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir <run>/panel
  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir /tmp/x --engine fake --n-items 20   # CPU test

Writes into --out-dir: panel_config.json (the resolved config incl. the benchmark spec), records_shard*.jsonl (one line per
model call: parsed answer, raw reply, seed, tokens, peer letters; by default also the exact prompt, the private reasoning and
any discarded retries), runs_shard*.jsonl (item id, gold, meta), metrics.json, metrics.md and decisions.jsonl
(scripts/panel_report.py). Load everything for analysis with steering_agents.panel.analysis.load_run(<dir>).
The saved prompts contain the item text: run folders stay out of git (experiments/ is ignored), never commit them.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.mas import Runner
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment config (configs/panel/*.yaml)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-items", type=int, default=None, help="override sample.n_items")
    ap.add_argument("--seed", type=int, default=None, help="override sample.seed")
    ap.add_argument("--rounds", type=int, default=None, help="override rounds")
    ap.add_argument("--agents", type=int, default=None, help="override agents.n (only without personas)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--wave", type=int, default=1000)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "fake"], help="fake: no model, for CPU tests")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--mtp", type=int, default=0, help="speculative decoding with the model's MTP head: tokens proposed per step (0 = off)")
    ap.add_argument("--mtp-fallback", action="store_true", help="if the engine fails to start with MTP, start it without (logged)")
    ap.add_argument("--no-save-logs", dest="save_logs", action="store_false",
                    help="do NOT store the prompts, the private reasoning and the discarded attempts (stored by default)")
    a = ap.parse_args()
    over = {}
    if a.n_items is not None or a.seed is not None:
        over["sample"] = {k: v for k, v in (("n_items", a.n_items), ("seed", a.seed)) if v is not None}
    if a.rounds is not None:
        over["rounds"] = a.rounds
    if a.agents is not None:
        over["agents"] = {"n": a.agents}
    cfg = S.load_experiment(a.config, over)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(dict(cfg, config_path=os.path.abspath(a.config)), open(os.path.join(a.out_dir, "panel_config.json"), "w"), indent=1)
    app = PanelApp(cfg)
    runs = app.runs(cfg["sample"]["n_items"], 1, cfg["sample"]["seed"])
    i, n = map(int, a.shard.split("/"))
    print(f"panel {cfg['benchmark_spec']['name']}: {len(runs)} items, {cfg['agents']['n']} agents, rounds 0+{cfg['rounds']}, "
          f"protocols {cfg['protocols']}, shard {i}/{n}", flush=True)
    if a.engine == "fake":
        from steering_agents.panel.fake import FakePanelEngine
        eng = FakePanelEngine(cfg["benchmark_spec"])
    else:
        from steering_agents.llm import Engine
        e = cfg["engine"]
        mk = lambda mtp: Engine(e.get("model", "Qwen/Qwen3.8-27B"), max_model_len=a.max_model_len, effort=e.get("effort", "medium"),
                                max_tokens=e.get("max_tokens", 12288), max_num_seqs=a.max_num_seqs, mtp=mtp)
        mtp_used = a.mtp
        try:
            eng = mk(a.mtp)
        except Exception as ex:
            if not (a.mtp and a.mtp_fallback):
                raise
            print(f"WARNING: engine failed to start with MTP={a.mtp} ({ex!r}); starting WITHOUT speculative decoding", flush=True)
            mtp_used = 0
            import gc
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            eng = mk(0)
        json.dump({"mtp_requested": a.mtp, "mtp_used": mtp_used, "max_model_len": a.max_model_len, "max_num_seqs": a.max_num_seqs},
                  open(os.path.join(a.out_dir, "engine.json"), "w"))
        print(f"engine ready, MTP {mtp_used}", flush=True)
    t0 = time.time()
    from panel_report import report

    def refresh(t):   # after every round: metrics.json / metrics.md / decisions.jsonl cover the rounds finished so far
        if n > 1:     # sharded runs are reported once all shards are done
            return
        try:
            report(a.out_dir, n_boot=200, quiet=True)
            print(f"[{time.time() - t0:7.0f}s] metrics refreshed after round {t - 1}", flush=True)
        except Exception as ex:   # a report problem must never stop the generation
            print(f"[{time.time() - t0:7.0f}s] metrics refresh failed after round {t - 1}: {ex!r}", flush=True)

    Runner(app, eng, a.out_dir, shard=(i, n), wave=a.wave, save_logs=a.save_logs, on_round=refresh,
           log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)).run(runs)
    json.dump({"seconds": time.time() - t0, "args": vars(a)}, open(os.path.join(a.out_dir, f"done_shard{i}of{n}.json"), "w"))
    if n == 1:
        report(a.out_dir)   # final report with the full bootstrap


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
