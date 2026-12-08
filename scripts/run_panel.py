"""Worker: run a multi-agent panel on a benchmark (one shard), then write its metrics. Resumable via records_shard*.jsonl.

  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir <run>/panel
  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir /tmp/x --engine fake --n-items 20   # CPU test

Writes into --out-dir: panel_config.json (the resolved config incl. the benchmark spec), records_shard*.jsonl (every reply),
runs_shard*.jsonl (item id, gold, meta; never the model input), metrics.json and metrics.md (scripts/panel_report.py).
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
    ap.add_argument("--save-logs", action="store_true", help="store every prompt and the private reasoning in the records")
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
        eng = Engine(e.get("model", "Qwen/Qwen3.8-27B"), max_model_len=a.max_model_len, effort=e.get("effort", "medium"),
                     max_tokens=e.get("max_tokens", 12288), max_num_seqs=a.max_num_seqs)
    t0 = time.time()
    Runner(app, eng, a.out_dir, shard=(i, n), wave=a.wave, save_logs=a.save_logs,
           log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)).run(runs)
    json.dump({"seconds": time.time() - t0, "args": vars(a)}, open(os.path.join(a.out_dir, f"done_shard{i}of{n}.json"), "w"))
    if n == 1:
        from panel_report import report
        report(a.out_dir)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
