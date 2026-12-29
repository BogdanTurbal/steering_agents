"""Login-node launcher for a panel run (one GPU job): writes the sbatch file, submits it, records the run.

  python scripts/launch_panel.py --config configs/panel/religion_debate.yaml --name religion_debate --hours 3
  python scripts/launch_panel.py --config ... --name ... --n-items 20 --hours 1 --dry-run      # look at the sbatch first
  SLURM_GPU_PARTITION=ghx4-interactive python scripts/launch_panel.py ...                       # interactive partition (<= 2 h)

The run folder is <experiments>/<name>_<timestamp>/ with slurm/, logs/ and panel/ (records, metrics.json, metrics.md).
Cluster settings come from the cluster profile, as for scripts/launch_mas_pipeline.py. Resume an interrupted run with
--resume <run folder> (saved replies are reused).
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import launch_mas_pipeline as LMP
from steering_agents import cluster as CL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="experiment config (configs/panel/*.yaml)")
    ap.add_argument("--name", help="run name (default: the config's file name)")
    ap.add_argument("--hours", type=int, default=3)
    ap.add_argument("--n-items", type=int, default=None)
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--after", default=None, help="Slurm job id(s) that must finish successfully first")
    ap.add_argument("--resume", default=None, help="existing run folder: resubmit it (saved replies are reused)")
    ap.add_argument("--mtp", type=int, default=0, help="speculative decoding with the model's MTP head (tokens per step; 0 = off)")
    ap.add_argument("--wave", type=int, default=None, help="items per wave (default: all items in one wave = one big batch per round)")
    ap.add_argument("--max-num-seqs", default=None, help="default: the cluster profile (300 on DeltaAI); an integer, or 'auto' (from GPU memory)")
    ap.add_argument("--rounds", type=int, default=None, help="override the config's revision rounds")
    ap.add_argument("--conda-env", default=None, help="conda env for the job (default: the cluster profile's, steering_agents)")
    ap.add_argument("--mem", default=None, help="host memory, e.g. 200G (default: the cluster profile's)")
    ap.add_argument("--thicket-profile", default=None, help="thicket configs: profile directory from launch_thicket_profile.py")
    ap.add_argument("--seed-r0", default=None, help="prior run dir or records_shard*.jsonl[.gz] to reuse cached Round-0 answers")
    ap.add_argument("--allow-partial-seed-r0", action="store_true", help="allow --seed-r0 when source lacks some Round-0 records")
    ap.add_argument("--force-seed-r0", action="store_true", help="allow --seed-r0 despite missing or differing engine/agent/instruction config")
    ap.add_argument("--expected-gen", type=int, default=None, help="expected generated tokens per call for --max-num-seqs auto")
    ap.add_argument("--after-any", action="store_true", help="start after the --after jobs END (any state), e.g. profiling shards that may hit their time box")
    ap.add_argument("--run-min", type=int, default=None, help="generation time box in minutes (default: hours*60 - 15)")
    ap.add_argument("--gpus", type=int, default=1, help="GPUs in the one job: the items are split into this many shards, one engine per GPU")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    LMP.CFG = CL.load(a.cluster)
    if a.resume:
        run = os.path.abspath(a.resume)
        old = json.load(open(os.path.join(run, "launch_manifest.json")))
        a.config, a.n_items = old["args"]["config"], old["args"].get("n_items")
        a.mtp, a.wave = old["args"].get("mtp", 0), old["args"].get("wave")
        a.max_num_seqs = old["args"].get("max_num_seqs", a.max_num_seqs)
        a.rounds = old["args"].get("rounds")
        a.conda_env, a.mem = old["args"].get("conda_env"), old["args"].get("mem")
        a.thicket_profile = old["args"].get("thicket_profile")
        a.seed_r0 = old["args"].get("seed_r0")
        a.allow_partial_seed_r0 = old["args"].get("allow_partial_seed_r0", False)
        a.force_seed_r0 = old["args"].get("force_seed_r0", False)
        a.expected_gen = old["args"].get("expected_gen")
        a.gpus = old["args"].get("gpus", 1)
        name = old["args"]["name"]
    else:
        assert a.config, "--config is required"
        name = a.name or os.path.splitext(os.path.basename(a.config))[0]
        run = os.path.join(LMP.CFG["paths"]["experiments"], f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    if a.conda_env:
        env0 = LMP.CFG["env"]["env_name"]
        LMP.CFG["env"]["setup"] = LMP.CFG["env"]["setup"].replace(f"conda activate {env0}", f"conda activate {a.conda_env}")
        assert a.conda_env in LMP.CFG["env"]["setup"], LMP.CFG["env"]["setup"]
    for d in ("slurm", "logs", "panel"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    cfg_path = os.path.abspath(a.config)
    v = LMP.CFG["vllm"]
    run_min = a.run_min or max(10, a.hours * 60 - 15)   # time box for generation; the report runs after it either way
    worker = (f"timeout -s TERM {run_min}m python scripts/run_panel.py --config {cfg_path} --out-dir {run}/panel "
        f"--max-model-len {v['max_model_len']} --max-num-seqs {a.max_num_seqs or v['max_num_seqs']}" + (f" --n-items {a.n_items}" if a.n_items else "")
        + (f" --mtp {a.mtp} --mtp-fallback" if a.mtp else "") + (f" --wave {a.wave}" if a.wave else "") + (f" --rounds {a.rounds}" if a.rounds else "")
        + (f" --thicket-profile {os.path.abspath(a.thicket_profile)}" if a.thicket_profile else "")
        + (f" --seed-r0 {os.path.abspath(a.seed_r0)}" if a.seed_r0 else "")
        + (" --allow-partial-seed-r0" if a.allow_partial_seed_r0 else "")
        + (" --force-seed-r0" if a.force_seed_r0 else "")
        + (f" --expected-gen {a.expected_gen}" if a.expected_gen is not None else ""))
    if a.gpus > 1:   # one engine per GPU, each on a shard of the items; the report merges the shards
        LMP.CFG["slurm"]["gres"] = f"gpu:{a.gpus}"
        LMP.CFG["slurm"]["gpu_job"] = dict(LMP.CFG["slurm"]["gpu_job"], cpus=8 * a.gpus)
        run_lines = [f"CUDA_VISIBLE_DEVICES={g} {worker} --shard {g}/{a.gpus} > {run}/logs/shard{g}of{a.gpus}_${{SLURM_JOB_ID}}.log 2>&1 &"
                     for g in range(a.gpus)]
        run_lines += ["RC=0; for p in $(jobs -p); do wait $p || RC=$?; done",
                      'echo "run_panel exit code $RC (124 = hit the time box); shard logs in logs/shard*.log"']
    else:
        run_lines = [worker, 'RC=$?; echo "run_panel exit code $RC (124 = hit the time box)"']
    body = "\n".join(run_lines + [
        f"python scripts/panel_report.py {run}/panel > {run}/panel/report.log 2>&1 || echo 'panel_report failed'",
        "exit $RC"])
    jid = LMP.sbatch(run, f"panel_{name}", body, a.dry_run, dep=a.after, hours=a.hours, mem=a.mem,
                     kind="afterany" if a.after_any else "afterok")
    mf = os.path.join(run, "launch_manifest.json")
    hist = json.load(open(mf)).get("launches", []) if os.path.exists(mf) else []
    json.dump({"kind": "panel", "run": run, "cluster": LMP.CFG["name"], "jobs": {"panel": [jid]},
               "args": dict(vars(a), name=name, config=cfg_path), "launches": hist + [{"time": time.ctime(), "job": jid}]},
              open(mf, "w"), indent=1)
    print(run)


if __name__ == "__main__":
    main()
