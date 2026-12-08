"""Launch the job requests in jobs/requests/*.yaml that have not been launched yet (run on the cluster login node).

Collaborators without cluster access describe a run in a YAML file (see jobs/requests/EXAMPLE.yaml.txt and docs/collaborator_guide.md)
and push it; the cluster owner pulls and runs

  python scripts/launch_requests.py              # dry run: shows the launcher commands and writes the sbatch files only
  python scripts/launch_requests.py --submit     # submit; appends one line per request to jobs/launched.jsonl
  python scripts/launch_requests.py --only NAME  # restrict to one request
  python scripts/launch_requests.py --check      # collaborators: validate the files (no cluster needed)

A request is launched at most once (its `name` is looked up in jobs/launched.jsonl). Fields of a request file:
  name        run name (required, unique; letters, digits, _ and -). The run folder is <experiments>/<name>_<timestamp>
  tier        smoke | pilot | medium | ablate | static | staticpy | debate10 | debate10x3 | full   (scripts/launch_mas_pipeline.py TIERS)
  apps        comma list of coding, hiring, review (default: all apps of the tier)
  variant     coding variant: rewrite | static | own | conf | secall | secdiv | secpers
  neutral     true/false (coding fixed-code variants: drop the "code is unchanged" sentences)
  extra       extra arguments for scripts/run_mas.py, e.g. "--reroll", "--taint", "--prob" or "--plant oracle --plant-labels {run:other_request}/coding/codeql_results.jsonl"
              ({run:NAME} is replaced by the run folder of the launched request NAME)
  after       name of another request that must finish successfully first (Slurm afterok)
  hours       job time limit: N, or per app "coding=4,review=16"
  shards      jobs per app: N, or per app "review=4"
  partition   ghx4 (default) or ghx4-interactive (<= 2 h, one job at a time, 2x cost, starts much sooner)
  confidence, controls, save_logs   true/false (launcher flags of the same name)
  max_model_len, max_num_seqs        vLLM overrides (default: cluster profile)
  lang        coding stubs: py (default), c, or all (both languages, as in the runs before 2026-12-01)
  panel       instead of tier: a benchmark-panel experiment config (configs/panel/*.yaml); with hours, n_items, after, partition
  n_items     panel requests: override the config's sample.n_items
  notes       free text (ignored)
"""
import argparse, glob, json, os, re, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REQ_DIR, LOG = os.path.join(ROOT, "jobs", "requests"), os.path.join(ROOT, "jobs", "launched.jsonl")
KNOWN = {"name", "tier", "panel", "n_items", "apps", "variant", "neutral", "extra", "after", "hours", "shards", "partition", "confidence", "controls",
         "save_logs", "max_model_len", "max_num_seqs", "lang", "notes"}
FLAGS = {"neutral": "--neutral", "confidence": "--confidence", "controls": "--controls", "save_logs": "--save-logs"}


def load_requests():
    import yaml
    reqs = []
    for p in sorted(glob.glob(os.path.join(REQ_DIR, "*.yaml")) + glob.glob(os.path.join(REQ_DIR, "*.yml"))):
        r = yaml.safe_load(open(p)) or {}
        bad = set(r) - KNOWN
        if bad:
            raise SystemExit(f"{p}: unknown field(s) {sorted(bad)}")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", str(r.get("name", ""))):
            raise SystemExit(f"{p}: `name` is required (letters, digits, _ and -)")
        if "tier" not in r and "panel" not in r:
            raise SystemExit(f"{p}: `tier` (MAS experiments) or `panel` (benchmark panels) is required")
        if r.get("panel"):   # validate the panel config now (needs only pyyaml): unknown aggregators, bad personas, missing spec
            sys.path.insert(0, ROOT)
            from steering_agents.panel.spec import load_experiment
            try:
                load_experiment(os.path.join(ROOT, r["panel"]))
            except Exception as e:
                raise SystemExit(f"{p}: panel config {r['panel']} is invalid: {e}")
        r["_file"] = os.path.relpath(p, ROOT)
        reqs.append(r)
    names = [r["name"] for r in reqs]
    dup = {n for n in names if names.count(n) > 1}
    if dup:
        raise SystemExit(f"duplicate request names: {sorted(dup)}")
    return reqs


def launched():
    if not os.path.exists(LOG):
        return {}
    return {d["name"]: d for d in map(json.loads, open(LOG)) if d.get("submitted")}


def deps(r):
    return set(re.findall(r"\{run:([A-Za-z0-9_-]+)\}", str(r.get("extra") or ""))) | ({r["after"]} if r.get("after") else set())


def command(r, done, dry):
    """Launcher command line. In a dry run, dependencies that are not launched yet get placeholders."""
    def run_of(n):
        if n in done:
            return done[n]
        if dry:
            return {"run_dir": f"<run dir of {n}>", "jobs": {"x": [f"<jobs of {n}>"]}}
        raise SystemExit(f"{r['name']} depends on {n}, which is not launched (add a request for it, or launch it first)")
    if r.get("panel"):   # benchmark panel (docs/panel_benchmarks.md): one GPU job via scripts/launch_panel.py
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "launch_panel.py"), "--config", os.path.join(ROOT, r["panel"]),
               "--name", r["name"]]
        for key in ("hours", "n_items"):
            if r.get(key) not in (None, ""):
                cmd += [f"--{key.replace('_', '-')}", str(r[key])]
        if r.get("after"):
            cmd.append("--after=" + ":".join(j for js in run_of(r["after"])["jobs"].values() for j in js))
        return cmd
    cmd = [sys.executable, os.path.join(ROOT, "scripts", "launch_mas_pipeline.py"), "--tier", str(r["tier"]), "--name", r["name"]]
    for key in ("apps", "variant", "hours", "shards", "max_model_len", "max_num_seqs", "lang"):
        if r.get(key) not in (None, ""):
            cmd += [f"--{key.replace('_', '-')}", str(r[key])]
    for key, flag in FLAGS.items():
        if r.get(key):
            cmd.append(flag)
    extra = str(r.get("extra") or "")
    for ref in re.findall(r"\{run:([A-Za-z0-9_-]+)\}", extra):
        extra = extra.replace(f"{{run:{ref}}}", run_of(ref)["run_dir"])
    if extra:
        cmd.append(f"--extra={extra}")
    if r.get("after"):
        cmd.append("--after=" + ":".join(j for js in run_of(r["after"])["jobs"].values() for j in js))
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--only", default=None)
    ap.add_argument("--check", action="store_true", help="validate the request files and print the launcher commands; needs only "
                    "Python + pyyaml (no cluster), for collaborators before pushing")
    a = ap.parse_args()
    done, reqs = launched(), load_requests()
    if a.check:
        for r in reqs:
            state = "already launched" if r["name"] in done else "will be launched"
            print(f"OK  {r['_file']}: {r['name']} ({state})\n    " + " ".join([os.path.basename(command(r, done, dry=True)[1])] + command(r, done, dry=True)[2:]))
        known = {r["name"] for r in reqs} | set(done)
        missing = {d for r in reqs for d in deps(r)} - known
        if missing:
            raise SystemExit(f"requests depend on unknown runs: {sorted(missing)}")
        return
    todo = [r for r in reqs if r["name"] not in done and (a.only is None or r["name"] == a.only)]
    if not todo:
        print("nothing to launch (all requests are in jobs/launched.jsonl)")
    order, names = [], {r["name"] for r in todo}   # dependencies first
    while todo:
        ready = [r for r in todo if not (deps(r) & names - {x["name"] for x in order})]
        if not ready:
            raise SystemExit("circular dependencies among: " + ", ".join(r["name"] for r in todo))
        order += ready
        todo = [r for r in todo if r not in ready]
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dry_done = dict(done)
    for r in order:
        cmd = command(r, done if a.submit else dry_done, dry=not a.submit)
        env = dict(os.environ)
        if r.get("partition"):
            env["SLURM_GPU_PARTITION"] = str(r["partition"])
        print(f"\n== {r['name']}  ({r['_file']}{', partition ' + str(r['partition']) if r.get('partition') else ''})\n  "
              + " ".join(cmd[1:]))
        out = subprocess.run(cmd + ([] if a.submit else ["--dry-run"]), env=env, capture_output=True, text=True)
        if out.returncode:
            print(out.stdout[-2000:], out.stderr[-2000:])
            raise SystemExit(f"launcher failed for {r['name']}")
        lines = out.stdout.strip().splitlines()
        run_dir, jobs = lines[-1].strip(), {}
        for ln in lines:
            m = re.match(r"submitted (\S+) (\S+)", ln)
            if m:
                jobs.setdefault(m.group(1), []).append(m.group(2))
        if a.submit:
            rec = {"name": r["name"], "request": r["_file"], "commit": commit, "submitted": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "run_dir": run_dir, "jobs": jobs, "partition": r.get("partition") or "default"}
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[r["name"]] = rec
            print("  submitted:", jobs, "->", run_dir)
        else:   # dry run: show the sbatch header, then remove the sbatch-only folder
            for sb in sorted(glob.glob(os.path.join(run_dir, "slurm", "*.sbatch"))):
                head = [l for l in open(sb) if l.startswith("#SBATCH --job-name")][0]
                print("  ", os.path.basename(sb), re.sub(r" --output.*", "", head.split("#SBATCH ")[1]).strip())
            if os.path.isdir(run_dir) and not glob.glob(os.path.join(run_dir, "*", "records_shard*")):
                import shutil
                shutil.rmtree(run_dir)
            dry_done[r["name"]] = {"run_dir": f"<run dir of {r['name']}>", "jobs": {"x": [f"<jobs of {r['name']}>"]}}


if __name__ == "__main__":
    main()
