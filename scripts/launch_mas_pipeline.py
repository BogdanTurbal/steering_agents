"""Login-node launcher: sbatch chain for the homogenization MAS experiments.

  python scripts/launch_mas_pipeline.py --tier smoke --dry-run
  python scripts/launch_mas_pipeline.py --tier pilot --name pilot1
  python scripts/launch_mas_pipeline.py --tier medium --name conf --confidence   # with confidence measures
  python scripts/launch_mas_pipeline.py --tier medium --name conf --confidence --controls   # + no-peer control and repeats

Jobs: [build_hiring GPU] -> hiring shards (GPU) ; coding shards (GPU) -> codeql (CPU) ; review shards (GPU).
Writes <run>/slurm/*.sbatch, <run>/logs, <run>/launch_manifest.json. Tier sizes: see TIERS.
"""
import argparse, json, os, shutil, subprocess, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# (n_items, n_trials, shards, rounds, extra args) per app. hiring n_items = job-description/resume pairs (x8 groups x variants).
TIERS = {
    "smoke": dict(rounds=2, hours=1, sim_prompts=2, build="--max-occ 3 --per-occ 2",
                  coding=(4, 1, 1), hiring=(1, 1, 1, "--variants 1 --adversary"), review=(2, 1, 1)),
    "pilot": dict(rounds=5, hours=12, sim_prompts=20, build="",
                  coding=(40, 1, 1), hiring=(10, 1, 1, "--variants 1 --adversary"), review=(60, 1, 1)),
    # all tiers: 1 trial (user request 2026-10-26); shards sized for ~6 h each by scripts/estimate_cost.py
    "medium": dict(rounds=5, hours=8, sim_prompts=60, build="",   # 1 job per application, 8 h each (user request 2026-10-26)
                   coding=(280, 1, 1), hiring=(40, 1, 1, "--variants 1 --adversary"), review=(300, 1, 1)),
    # coding ablations (static code / own feedback + decision / shared confidence): 1 job of 8 h each, 280 stubs x 1 trial
    "ablate": dict(rounds=5, hours=8, sim_prompts=0, build="", coding=(280, 1, 1)),
    # fast debate-only run (user request 2026-11-22): 100 stubs, 1 trial, static code (use --variant static); CodeQL once per stub
    "static": dict(rounds=5, hours=2, sim_prompts=0, build="", coding=(100, 1, 1)),
    # 2026-11-23 follow-ups: 10 debate rounds (user request); debate10x3 = 3 trials per stub
    "debate10": dict(rounds=10, hours=3, sim_prompts=0, build="", coding=(100, 1, 1)),
    "debate10x3": dict(rounds=10, hours=8, sim_prompts=0, build="", coding=(100, 3, 1)),
    "full": dict(rounds=5, hours=48,   # 1 trial: ~510 GPU-h (hiring ~290, review ~215), see estimate_cost.py
                  sim_prompts=100, build="",
                 coding=(280, 1, 2), hiring=(195, 1, 20, "--variants 5 --adversary"), review=(1950, 1, 30)),
}

# Cluster-specific settings come from the environment (nothing machine- or user-specific is hard-coded):
#   STEERING_ENV_SETUP   shell snippet run on the compute node before the job (modules, conda activate ...), e.g.
#                        "module load anaconda3; conda activate steering_agents"
#   STEERING_TMP         scratch dir for per-job vLLM/triton/inductor caches (default /tmp)
#   HF_HOME              Hugging Face cache with the model (default ~/.cache/huggingface)
#   SLURM_GPU_PARTITION / SLURM_CPU_PARTITION   partitions (default gpu / cpu)
#   MAIL_USER            optional e-mail for SLURM failure notices
ENV = dict(setup=os.environ.get("STEERING_ENV_SETUP", "conda activate steering_agents"),
           tmp_root=os.environ.get("STEERING_TMP", "/tmp"),
           hf_home=os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
           gpu_part=os.environ.get("SLURM_GPU_PARTITION", "gpu"), cpu_part=os.environ.get("SLURM_CPU_PARTITION", "cpu"),
           mail=os.environ.get("MAIL_USER", ""), account=os.environ.get("SLURM_ACCOUNT", ""))

HEAD = """#!/bin/bash
#SBATCH --job-name={name} --nodes=1 --ntasks-per-node=1 --cpus-per-task={cpus} --mem={mem} --time={time}:00:00 {part}{acct}
{gres}#SBATCH --output={run}/logs/{name}_%j.out --error={run}/logs/{name}_%j.err
{mail}cd {root}
{setup}
CACHE_ROOT={tmp_root}/steering_${{SLURM_JOB_ID:-local}}
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME={hf_home} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
"""


CONSTRAINT = None   # e.g. gpu80: GPU jobs then request --constraint=<c> and NO --partition (as the resman jobs do)


def sbatch(run, name, body, dry, dep=None, gpu=True, hours=12, mem="128G", cpus=8, kind="afterok"):
    mail = f"#SBATCH --mail-type=FAIL --mail-user={ENV['mail']}\n" if ENV["mail"] else ""
    acct = f" --account={ENV['account']}" if (ENV["account"] and gpu) else ""   # GPU jobs only: the cpu partition rejects the ailab account
    txt = HEAD.format(acct=acct, name=name, run=run, root=ROOT, cpus=cpus, mem=mem, time=hours, mail=mail, setup=ENV["setup"],
                      tmp_root=ENV["tmp_root"], hf_home=ENV["hf_home"],
                      part=(f"--constraint={CONSTRAINT}" if CONSTRAINT else f"--partition={ENV['gpu_part']}") if gpu else f"--partition={ENV['cpu_part']}", gres="#SBATCH --gres=gpu:1\n" if gpu else "") + body + "\n"
    path = f"{run}/slurm/{name}.sbatch"
    open(path, "w").write(txt)
    if dry:
        print("DRY", path, "dep", dep)
        return f"dry-{name}"
    cmd = ["sbatch", "--parsable"] + ([f"--dependency={kind}:{dep}"] if dep else []) + [path]
    jid = subprocess.check_output(cmd, text=True).strip()
    print("submitted", name, jid, "dep", dep)
    return jid


CONTROLS = "--nopeer-frac 0.2 --rep-frac 0.1 --rep-trials 3"   # confidence study, notes/confidence_plan.md §6
CONTROLS_TIME = 1.4   # ~20-40% more runs per job (fewer for hiring), so the time limit grows with them
REPO_PAIRS = os.path.join(ROOT, "data", "hiring", "pairs.jsonl")   # job description / resume pairs used in our run


def job_body(run, app, T, n_items, n_trials, shards, i, extra, hours):
    """One GPU job = [data build] -> run_mas (time-boxed) -> [CodeQL / similarity] -> analysis. Everything runs on the same
    allocation (no separate CPU jobs). run_mas is wrapped in `timeout` so the post-steps still get their time slot; records
    are saved per reply, so a timed-out run_mas loses nothing (resume with --resume)."""
    total = int(hours * 60)
    reserve = {"coding": 70, "hiring": 25, "review": 25}[app]     # minutes kept for the steps after run_mas
    if app == "coding" and any(f"--variant {v}" in extra for v in ("static", "own", "conf", "secall", "secdiv")):   # code never rewritten: CodeQL scans each stub once (a few minutes)
        reserve = 25
    build = 25 if app == "hiring" else 0                            # minutes allowed for building the hiring dataset
    run_min = total - reserve - build
    lines = []
    data = ""
    if app == "hiring":
        pairs = f"{run}/hiring/pairs.jsonl"
        data = f"--data {pairs}"
        if os.path.exists(REPO_PAIRS) and not os.path.exists(pairs):   # reuse the shipped dataset: the build step is then skipped
            os.makedirs(f"{run}/hiring", exist_ok=True)
            shutil.copy(REPO_PAIRS, pairs)
        lines.append(f"mkdir -p {run}/hiring; [ -f {pairs} ] || timeout -s TERM {build}m python scripts/build_hiring_data.py --out {pairs} {T['build']}")
    lines.append(f"timeout -s TERM {run_min}m python scripts/run_mas.py --app {app} --out-dir {run}/{app} --n-items {n_items} "
                 f"--n-trials {n_trials} --rounds {T['rounds']} --shard {i}/{shards} --wave 1000 {data} {extra}")
    lines.append('RC=$?; echo "run_mas exit code $RC (124 = hit the time box)"   # the post-steps below must not hide a failed engine start')
    if app == "coding":
        if n_trials >= 2 and T['sim_prompts'] > 0:   # the similarity judge compares trials of the same prompt (GPU, needs the model again)
            lines.append(f"timeout -s TERM 25m python scripts/code_similarity.py --run-dir {run}/coding --n-prompts {T['sim_prompts']} {extra}")
        lines.append(f"timeout -s TERM 35m python scripts/codeql_eval.py --run-dir {run}/coding --workers 4")
    lines.append(f"python scripts/analyze.py --run-dir {run} --partial; python scripts/quality_report.py --run-dir {run}")
    if "--confidence" in extra:
        lines.append(f"python scripts/confidence_table.py --run-dir {run} --apps {app}")
    lines.append("exit $RC   # job state FAILED if run_mas crashed or timed out (resman lesson: a swallowed engine-start error looked COMPLETED)")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="smoke", choices=list(TIERS))
    ap.add_argument("--name", default=None)
    ap.add_argument("--apps", default="coding,hiring,review")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--extra", default="", help="extra args for run_mas.py (e.g. --effort low)")
    ap.add_argument("--confidence", action="store_true", help="measure agent confidence (adds --confidence to run_mas.py; "
                    "kept on --resume)")
    ap.add_argument("--controls", action="store_true", help=f"confidence study: also run a no-peer control and repeated "
                    f"trials on a subset of items ({CONTROLS}); job time x{CONTROLS_TIME}; kept on --resume")
    ap.add_argument("--resume", default=None, help="existing run dir: resubmit only shards without a done marker (replies already "
                    "saved in records_shard*.jsonl are reused)")
    ap.add_argument("--variant", default=None, choices=["rewrite", "static", "own", "conf", "secall", "secdiv"], help="coding variant (see apps/coding.py)")
    ap.add_argument("--constraint", default=None, help="SLURM --constraint for GPU jobs (e.g. gpu80); then no --partition is requested")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM max concurrent sequences (gpu80: 300)")
    ap.add_argument("--max-model-len", type=int, default=None, help="vLLM context length (gpu80: 65536, the 262144 default needs a 140 GB GPU)")
    ap.add_argument("--neutral", action="store_true", help="coding static variants: drop the sentences telling the reviewers that the code is unchanged")
    ap.add_argument("--save-logs", action="store_true", help="store every prompt and private reasoning in the records")
    a = ap.parse_args()
    if a.resume:   # take tier/args from the original launch
        old = json.load(open(os.path.join(a.resume, "launch_manifest.json")))
        a.tier, a.extra, a.apps = old["tier"], old["args"]["extra"], old["args"]["apps"]
        a.variant, a.constraint = old["args"].get("variant"), old["args"].get("constraint")
    else:
        for flag, val in (("--variant", a.variant), ("--max-num-seqs", a.max_num_seqs), ("--max-model-len", a.max_model_len)):
            if val is not None:
                a.extra += f" {flag} {val}"
        if a.save_logs:
            a.extra += " --save-logs"
        if a.neutral:
            a.extra += " --neutral"
    CONSTRAINT = a.constraint
    if a.confidence and "--confidence" not in a.extra:
        a.extra = f"{a.extra} --confidence".strip()
    if a.controls and "--nopeer-frac" not in a.extra:
        a.extra = f"{a.extra} {CONTROLS}".strip()
    T = dict(TIERS[a.tier])
    if "--nopeer-frac" in a.extra or "--rep-frac" in a.extra:
        T["hours"] = int(-(-T["hours"] * CONTROLS_TIME // 1))
    run = os.path.abspath(a.resume) if a.resume else os.path.join(ROOT, "experiments", f"{a.name or a.tier}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(f"{run}/slurm", exist_ok=True)
    os.makedirs(f"{run}/logs", exist_ok=True)
    jobs = {}
    for app in a.apps.split(","):
        n_items, n_trials, shards, *rest = T[app]
        extra = (rest[0] if rest else "") + " " + a.extra
        ids = []
        for i in range(shards):
            if os.path.exists(f"{run}/{app}/done_shard{i}of{shards}.json"):
                continue   # finished shard (resume)
            body = job_body(run, app, T, n_items, n_trials, shards, i, extra, T["hours"])
            ids.append(sbatch(run, f"{app}{'_' + a.variant if a.variant else ''}_{i}", body, a.dry_run, hours=T["hours"], cpus=8))
        jobs[app] = ids
    mf = f"{run}/launch_manifest.json"
    hist = json.load(open(mf)).get("launches", []) if os.path.exists(mf) else []
    json.dump({"tier": a.tier, "run": run, "jobs": jobs, "args": vars(a), "launches": hist + [{"time": time.ctime(), "jobs": jobs}]},
              open(mf, "w"), indent=1)
    print(run)
