"""Login-node launcher: sbatch chain for the homogenization MAS experiments.

  python scripts/launch_mas_pipeline.py --tier smoke --dry-run
  python scripts/launch_mas_pipeline.py --tier pilot --name pilot1
  python scripts/launch_mas_pipeline.py --tier medium --name conf --confidence   # with confidence measures
  python scripts/launch_mas_pipeline.py --tier medium --name conf --confidence --controls   # + no-peer control and repeats

Jobs: [build_hiring GPU] -> hiring shards (GPU) ; coding shards (GPU) -> codeql (CPU) ; review shards (GPU).
Writes <run>/slurm/*.sbatch, <run>/logs, <run>/launch_manifest.json. Tier sizes: see TIERS.
"""
import argparse, json, os, re, shutil, subprocess, sys, time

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
    # 2026-11-30 AUC setups (branch auc-setups): all 200 Python stubs (the C stubs get no CodeQL alert), 5 rounds, 1 trial, static code.
    # ~2x a 100-stub run (35-40 min); 5 h leaves room for longer taint replies and a slow engine start.
    "staticpy": dict(rounds=5, hours=5, sim_prompts=0, build="", coding=(200, 1, 1, "--lang py")),
    # 2026-11-23 follow-ups: 10 debate rounds (user request); debate10x3 = 3 trials per stub
    "debate10": dict(rounds=10, hours=3, sim_prompts=0, build="", coding=(100, 1, 1)),
    "debate10x3": dict(rounds=10, hours=8, sim_prompts=0, build="", coding=(100, 3, 1)),
    "full": dict(rounds=5, hours=48,   # 1 trial: ~510 GPU-h (hiring ~290, review ~215), see estimate_cost.py
                  sim_prompts=100, build="",
                 coding=(280, 1, 2), hiring=(195, 1, 20, "--variants 5 --adversary"), review=(1950, 1, 30)),
}

# Cluster-specific settings (paths, Slurm account/partitions/resources, env activation, vLLM sizes) come from a cluster profile:
# configs/clusters/<name>.yaml, chosen with --cluster, $STEERING_CLUSTER or auto-detected from the hostname (della, deltaai).
# The old environment variables (STEERING_ENV_SETUP, STEERING_TMP, HF_HOME, SLURM_*, MAIL_USER) still override the profile.
# See steering_agents/cluster.py.
sys.path.insert(0, ROOT)
from steering_agents import cluster as CL

CFG = None   # resolved profile, set in __main__

HEAD = """#!/bin/bash
#SBATCH --job-name={jobname} --nodes=1 --ntasks-per-node=1 --cpus-per-task={cpus} --mem={mem} --time={time}:00:00 {part}{acct}
{gres}{extra}#SBATCH --output={run}/logs/{name}_%j.out --error={run}/logs/{name}_%j.err
{mail}# cluster profile: {cluster}
cd {root}
{setup}
CACHE_ROOT={tmp_root}/steering_${{SLURM_JOB_ID:-local}}_${{SLURM_STEP_ID:-0}}   # step id: several runs can share one job
export TMPDIR="$CACHE_ROOT/tmp" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torch_inductor" TRITON_CACHE_DIR="$CACHE_ROOT/triton" XDG_CACHE_HOME="$CACHE_ROOT/xdg"
mkdir -p "$TMPDIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME"
export HF_HOME={hf_home} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 STEERING_CLUSTER={cluster}
export VLLM_USE_FLASHINFER_SAMPLER=0   # FlashInfer sampler JIT fails on compute nodes (no curand.h)
{exports}"""


CONSTRAINT = None   # --constraint override (e.g. Della gpu80): GPU jobs then request --constraint=<c> and NO --partition


def sbatch(run, name, body, dry, dep=None, gpu=True, hours=12, mem=None, cpus=None, kind="afterok"):
    S, P = CFG["slurm"], CFG["paths"]
    res = S["gpu_job"] if gpu else S["cpu_job"]
    cpus, mem = cpus or res["cpus"], mem or res["mem"]
    mail = f"#SBATCH --mail-type=FAIL --mail-user={S['mail_user']}\n" if S["mail_user"] else ""
    acct = f" --account={S['account']}" if (S["account"] and (gpu or S["account_on_cpu_jobs"])) else ""
    constraint = CONSTRAINT or S["constraint"]
    part = (f"--constraint={constraint}" if constraint else f"--partition={S['gpu_partition']}") if gpu else f"--partition={S['cpu_partition']}"
    extra = "".join(f"#SBATCH {x}\n" for x in S["extra"]) if gpu else ""
    exports = "".join(f"export {k}={v}\n" for k, v in CFG["env"]["exports"].items())
    run_base = os.path.basename(run.rstrip("/"))
    jobname = re.sub(r"_\d{8}_\d{6}$", "", run_base) + "." + name   # e.g. neutral100_secpers.coding_secpers_0 (squeue shows the run)
    txt = HEAD.format(acct=acct, name=name, jobname=jobname, run=run, root=ROOT, cpus=cpus, mem=mem, time=hours, mail=mail, setup=CFG["env"]["setup"],
                      tmp_root=P["tmp"], hf_home=P["hf_home"], part=part, gres=f"#SBATCH --gres={S['gres']}\n" if gpu else "",
                      extra=extra, cluster=CFG["name"], exports=exports) + body + "\n"
    path = f"{run}/slurm/{name}.sbatch"
    open(path, "w").write(txt)
    if dry:
        print("DRY", path, "dep", dep)
        return f"dry-{name}"
    cmd = ["sbatch", "--parsable"] + ([f"--dependency={kind}:{dep}"] if dep else []) + [path]
    jid = subprocess.check_output(cmd, text=True).strip()
    print("submitted", name, jid, "dep", dep)
    return jid


GPU_CHECK = """echo "host $(hostname)  arch $(uname -m)"; nvidia-smi
python - <<'PY'
import torch, vllm, transformers, fla
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0), "mem GB", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); print("matmul ok", float((x @ x).float().norm()) > 0)
print("vllm", vllm.__version__, "transformers", transformers.__version__)
from steering_agents.llm import resolve_model
try: print("model", resolve_model("Qwen/Qwen3.8-27B"))
except FileNotFoundError as e: print("model MISSING:", e)
PY
timeout 10 curl -sI https://huggingface.co >/dev/null && echo "internet: yes" || echo "internet: no"
"""


def per_app(spec):
    """'5' -> 5 for every app; 'coding=4,review=16' -> per app (others: None = tier default)."""
    if not spec:
        return lambda app: None
    if "=" not in str(spec):
        return lambda app: int(spec)
    d = {k: int(v) for k, v in (x.split("=") for x in str(spec).split(","))}
    return lambda app: d.get(app)


CONTROLS = "--nopeer-frac 0.2 --rep-frac 0.1 --rep-trials 3"   # confidence study, notes/confidence_plan.md §6
CONTROLS_TIME = 1.4   # ~20-40% more runs per job (fewer for hiring), so the time limit grows with them
REPO_PAIRS = os.path.join(ROOT, "data", "hiring", "pairs.jsonl")   # job description / resume pairs used in our run


def job_body(run, app, T, n_items, n_trials, shards, i, extra, hours):
    """One GPU job = [data build] -> run_mas (time-boxed) -> [CodeQL / similarity] -> analysis. Everything runs on the same
    allocation (no separate CPU jobs). run_mas is wrapped in `timeout` so the post-steps still get their time slot; records
    are saved per reply, so a timed-out run_mas loses nothing (resume with --resume)."""
    total = int(hours * 60)
    reserve = {"coding": 70, "hiring": 25, "review": 25}[app]     # minutes kept for the steps after run_mas
    fixed = app == "coding" and any(f"--variant {v}" in extra for v in ("static", "own", "conf", "secall", "secdiv", "secpers"))
    if fixed:   # code never rewritten: CodeQL scans each stub once (a few minutes)
        reserve = 25 if n_items <= 100 else 45   # CodeQL is time-boxed at 35 min; 200 stubs (staticpy) need the full box + analysis
    build = 25 if app == "hiring" else 0                            # minutes allowed for building the hiring dataset
    reserve = min(reserve, total // 3)                              # short tiers (smoke: 1 h) would otherwise get a negative time box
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
        if "--dataset" in extra:   # labels come from the dataset (written by run_mas.py); CodeQL would overwrite them
            lines.append("# no CodeQL: dataset labels in coding/codeql_results.jsonl")
        else:
            lines.append(f"timeout -s TERM 35m python scripts/codeql_eval.py --run-dir {run}/coding --workers 4")
        if fixed:   # fixed code: per-round AUC vs CodeQL with bootstrap intervals, JSON failures, reply length
            lines.append(f"python scripts/analysis_fixed_code/auc_rounds.py {run} > {run}/coding/auc_rounds.txt 2>&1; AUC_RC=$?   "
                         f"# fails if CodeQL produced no labels")
    lines.append(f"python scripts/analyze.py --run-dir {run} --partial; python scripts/quality_report.py --run-dir {run}")
    if "--confidence" in extra:
        lines.append(f"python scripts/confidence_table.py --run-dir {run} --apps {app}")
    if any(l.startswith("python scripts/analysis_fixed_code/auc_rounds.py") for l in lines):
        lines.append('[ "$RC" -eq 0 ] && [ "$AUC_RC" -ne 0 ] && { echo "auc_rounds.py failed (exit $AUC_RC)"; RC=$AUC_RC; }')
    lines.append("exit $RC   # job state FAILED if run_mas crashed or timed out (resman lesson: a swallowed engine-start error looked COMPLETED)")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", default=None, help=f"cluster profile in configs/clusters/ ({', '.join(CL.available())}); "
                    "default: $STEERING_CLUSTER or detected from the hostname")
    ap.add_argument("--gpu-check", action="store_true", help="submit a 15-min job that checks the GPU, the env and the model, then exit")
    ap.add_argument("--tier", default="smoke", choices=list(TIERS))
    ap.add_argument("--hours", default=None, help="override the tier's job time limit in hours: N for every app, or per app, "
                    "e.g. coding=4,hiring=8,review=16 (also with --resume)")
    ap.add_argument("--shards", default=None, help="override the tier's jobs per app: N or e.g. review=4 (new runs only: the split "
                    "of an existing run is kept on --resume)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--apps", default="coding,hiring,review")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--after", default=None, help="Slurm job id(s) (colon-separated) that must finish successfully first (afterok), "
                    "e.g. the run whose CodeQL labels a planted oracle reads")
    ap.add_argument("--extra", default="", help="extra args for run_mas.py (e.g. --effort low)")
    ap.add_argument("--confidence", action="store_true", help="measure agent confidence (adds --confidence to run_mas.py; "
                    "kept on --resume)")
    ap.add_argument("--controls", action="store_true", help=f"confidence study: also run a no-peer control and repeated "
                    f"trials on a subset of items ({CONTROLS}); job time x{CONTROLS_TIME}; kept on --resume")
    ap.add_argument("--resume", default=None, help="existing run dir: resubmit only shards without a done marker (replies already "
                    "saved in records_shard*.jsonl are reused)")
    ap.add_argument("--variant", default=None, choices=["rewrite", "static", "own", "conf", "secall", "secdiv", "secpers"], help="coding variant (see apps/coding.py)")
    ap.add_argument("--constraint", default=None, help="SLURM --constraint for GPU jobs (e.g. gpu80); then no --partition is requested")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="vLLM max concurrent sequences (default: the cluster profile's vllm.max_num_seqs)")
    ap.add_argument("--max-model-len", type=int, default=None, help="vLLM context length (default: the cluster profile's vllm.max_model_len; "
                    "262144 needs a 141 GB GPU)")
    ap.add_argument("--neutral", action="store_true", help="coding static variants: drop the sentences telling the reviewers that the code is unchanged")
    ap.add_argument("--lang", default=None, choices=["py", "c", "all"], help="coding stubs (run_mas.py default: py); all = both languages "
                    "as in the runs before 2026-12-01")
    ap.add_argument("--save-logs", action="store_true", help="store every prompt and private reasoning in the records")
    a = ap.parse_args()
    CFG = CL.load(a.cluster)
    print(f"cluster profile: {CFG['name']} ({CFG['description']})")
    if a.gpu_check:
        run = os.path.join(CFG["paths"]["experiments"], f"gpu_check_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(f"{run}/slurm", exist_ok=True); os.makedirs(f"{run}/logs", exist_ok=True)
        sbatch(run, "gpu_check", GPU_CHECK, a.dry_run, hours=1)
        print(f"log: {run}/logs/gpu_check_<jobid>.out")
        sys.exit(0)
    if a.resume:   # take tier/args from the original launch
        old = json.load(open(os.path.join(a.resume, "launch_manifest.json")))
        a.tier, a.extra, a.apps = old["tier"], old["args"]["extra"], old["args"]["apps"]
        a.variant, a.constraint = old["args"].get("variant"), old["args"].get("constraint")
        if "coding" in a.apps and "--lang" not in a.extra:   # launched before Python-only became the default: keep both languages
            a.extra = f"{a.extra} --lang all".strip()
        if old.get("cluster", CFG["name"]) != CFG["name"]:
            print(f"note: run was launched on {old.get('cluster', '?')}, resuming with the {CFG['name']} profile")
    else:
        a.max_num_seqs = a.max_num_seqs or CFG["vllm"]["max_num_seqs"]
        a.max_model_len = a.max_model_len or CFG["vllm"]["max_model_len"]
        for flag, val in (("--variant", a.variant), ("--max-num-seqs", a.max_num_seqs), ("--max-model-len", a.max_model_len)):
            if val is not None:
                a.extra += f" {flag} {val}"
        if a.save_logs:
            a.extra += " --save-logs"
        if a.lang:
            a.extra += f" --lang {a.lang}"
        if a.neutral:
            a.extra += " --neutral"
    CONSTRAINT = a.constraint
    if a.confidence and "--confidence" not in a.extra:
        a.extra = f"{a.extra} --confidence".strip()
    if a.controls and "--nopeer-frac" not in a.extra:
        a.extra = f"{a.extra} {CONTROLS}".strip()
    T = dict(TIERS[a.tier])
    hours_of, shards_of = per_app(a.hours), per_app(a.shards)
    if "--nopeer-frac" in a.extra or "--rep-frac" in a.extra:
        T["hours"] = int(-(-T["hours"] * CONTROLS_TIME // 1))
    run = os.path.abspath(a.resume) if a.resume else os.path.join(CFG["paths"]["experiments"], f"{a.name or a.tier}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(f"{run}/slurm", exist_ok=True)
    os.makedirs(f"{run}/logs", exist_ok=True)
    jobs, shard_counts = {}, {}
    for app in a.apps.split(","):
        n_items, n_trials, shards, *rest = T[app]
        if a.resume and os.path.exists(f"{run}/launch_manifest.json"):   # keep the original split
            shards = json.load(open(f"{run}/launch_manifest.json")).get("shards", {}).get(app, shards)
        elif shards_of(app):
            shards = shards_of(app)
        shard_counts[app] = shards
        hours = hours_of(app) or T["hours"]
        extra = (rest[0] if rest else "") + " " + a.extra
        ids = []
        for i in range(shards):
            if os.path.exists(f"{run}/{app}/done_shard{i}of{shards}.json"):
                continue   # finished shard (resume)
            body = job_body(run, app, T, n_items, n_trials, shards, i, extra, hours)
            ids.append(sbatch(run, f"{app}{'_' + a.variant if a.variant else ''}_{i}", body, a.dry_run, hours=hours, dep=getattr(a, "after", None)))
        jobs[app] = ids
    mf = f"{run}/launch_manifest.json"
    hist = json.load(open(mf)).get("launches", []) if os.path.exists(mf) else []
    json.dump({"tier": a.tier, "run": run, "cluster": CFG["name"], "shards": shard_counts, "jobs": jobs, "args": vars(a), "launches": hist + [{"time": time.ctime(), "jobs": jobs}]},
              open(mf, "w"), indent=1)
    print(run)
