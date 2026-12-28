"""Login-node launcher for neural-thicket profiling (scripts/thicket_profile.py): one GPU job per shard, all writing into one
run folder <experiments>/<name>_<timestamp>/profile/. Resubmitting with --resume skips finished candidates.

  python scripts/launch_thicket_profile.py --config configs/thicket/healthcare_qwen38_profile.yaml --shards 4 --hours 2 --dry-run
  python scripts/launch_thicket_profile.py --resume <run folder> --hours 2          # finish the candidates still missing
Then: python scripts/thicket_select.py --profile <run>/profile --summary
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import launch_mas_pipeline as LMP
from steering_agents import cluster as CL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="profile config (configs/thicket/*.yaml)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--shards", type=int, default=4, help="parallel GPU jobs; candidates are dealt round-robin")
    ap.add_argument("--hours", type=int, default=2)
    ap.add_argument("--mtp", type=int, default=0)
    ap.add_argument("--max-num-seqs", default=None)
    ap.add_argument("--conda-env", default=None)
    ap.add_argument("--mem", default="110G", help="host memory: the weight snapshot lives in CPU RAM (Qwen3.8 profiling peaked at 86 GiB); 110G fits a quarter-node slot")
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    LMP.CFG = CL.load(a.cluster)
    if a.resume:
        run = os.path.abspath(a.resume)
        old = json.load(open(os.path.join(run, "launch_manifest.json")))["args"]
        for k in ("config", "name", "shards", "mtp", "max_num_seqs", "conda_env", "mem"):
            setattr(a, k, old.get(k, getattr(a, k)))
    else:
        assert a.config, "--config is required"
        a.name = a.name or os.path.splitext(os.path.basename(a.config))[0]
        run = os.path.join(LMP.CFG["paths"]["experiments"], f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    if a.conda_env:
        env0 = LMP.CFG["env"]["env_name"]
        LMP.CFG["env"]["setup"] = LMP.CFG["env"]["setup"].replace(f"conda activate {env0}", f"conda activate {a.conda_env}")
    for d in ("slurm", "logs", "profile"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    v = LMP.CFG["vllm"]
    run_min = max(10, a.hours * 60 - 10)
    jobs = []
    for i in range(a.shards):
        body = (f"timeout -s TERM {run_min}m python scripts/thicket_profile.py --config {os.path.abspath(a.config)} "
                f"--out-dir {run}/profile --shard {i}/{a.shards} --max-model-len {v['max_model_len']} "
                f"--max-num-seqs {a.max_num_seqs or v['max_num_seqs']}" + (f" --mtp {a.mtp}" if a.mtp else ""))
        jobs.append(LMP.sbatch(run, f"thicket_profile_{i}of{a.shards}", body, a.dry_run, hours=a.hours, mem=a.mem))
    json.dump({"kind": "thicket_profile", "run": run, "cluster": LMP.CFG["name"], "jobs": {"profile": jobs},
               "args": dict(vars(a), config=os.path.abspath(a.config))}, open(os.path.join(run, "launch_manifest.json"), "w"), indent=1)
    print(run)


if __name__ == "__main__":
    main()
