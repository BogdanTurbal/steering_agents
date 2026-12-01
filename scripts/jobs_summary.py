"""Summary of every launched run (one row per Slurm job) and a copy of the run logs for the repository. Run on the cluster login node.

  python scripts/jobs_summary.py                       # writes results/<cluster>/JOBS.md and jobs.json
  python scripts/jobs_summary.py --copy-runs           # also copies the finished run folders (without codeql_work) to results/<cluster>/runs/

Sources: each run's launch_manifest.json (job ids, flags), done_shard*.json (generation time), analysis/quality_report.md (replies,
tokens) and `sacct` (submit/start/end, state). Runs launched through jobs/requests/ are also listed in jobs/launched.jsonl.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from steering_agents.cluster import load

WHAT = {   # human description by run-name prefix (longest match wins); unknown runs fall back to their flags
    "gpu_check": "GPU / environment / model check (15-min job)",
    "smoke_ctx262k_coding": "smoke test, coding (4 stubs, 2 rounds, rewrite), 262k context",
    "smoke_ctx262k_review_3h": "smoke test, review, 3 h limit (cancelled before start; duplicate)",
    "smoke_ctx262k_review": "smoke test, peer review (2 papers, 2 rounds), 262k context; waited 86 min on ghx4, then moved to ghx4-interactive and started 3 min later",
    "smoke_ctx262k": "smoke test, coding + hiring (coding failed: time-box bug, fixed and rerun)",
    "neutral100_secall": "4 identical security reviewers, neutral prompt, 100 stubs x 5 rounds (rerun of the Della result)",
    "neutral100_secpers": "4 security personalities (new), neutral, 100 stubs x 5 rounds",
    "r10_plant_reject": "3 identical + planted 'found a vulnerability, 1' (new), 100 stubs x 10 rounds",
    "r10_plant_oracle_strong": "3 identical + planted oracle, emphatic wording (new), 100 stubs x 10 rounds",
    "r10_plant_oracle_evidence": "3 identical + planted oracle, 'I ran CodeQL' wording (new), 100 stubs x 10 rounds",
    "r10_taint_secall_p5": "taint prompt, 5 identical reviewers, 100 Python stubs x 10 rounds (8 reached); shares a 2-GPU job with the next run",
    "r10_taint_secpers_p5": "taint prompt, 5 personalities, 100 Python stubs x 10 rounds (8 reached); shares a 2-GPU job with the previous run",
    "scp_vuln_secall_p5": "SecCodePLT, 100 tasks x vulnerable/patched (200 items), 'vuln' objective, 5 identical reviewers, 5 rounds",
    "scp_vuln_secpers_p5": "SecCodePLT, same 200 items, 'vuln' objective, 5 personalities, 5 rounds",
    "scp_vulnsc_secall_p5": "SecCodePLT, same 200 items, 'vulnsc' objective (+ severity, confidence), 5 identical reviewers, 5 rounds",
}


def sacct(jid):
    out = subprocess.run(["sacct", "-j", jid, "-X", "-n", "-P", "-o", "state,submit,start,end,elapsed,partition,timelimit"],
                         capture_output=True, text=True).stdout.strip().splitlines()
    if not out:
        return {}
    k = ["state", "submit", "start", "end", "elapsed", "partition", "timelimit"]
    return dict(zip(k, out[0].split("|")))


def minutes(a, b):
    try:
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).total_seconds() / 60
    except (TypeError, ValueError):
        return None


def fmt_min(m):
    if m is None:
        return ""
    return f"{m:.0f} min" if m < 90 else f"{m / 60:.1f} h"


def describe(name, args):
    for p in sorted(WHAT, key=len, reverse=True):
        if name.startswith(p):
            return WHAT[p]
    return f"tier {args.get('tier', '?')}, {args.get('extra', '')}".strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--copy-runs", action="store_true")
    a = ap.parse_args()
    cfg = load(a.cluster)
    E, out_dir = cfg["paths"]["experiments"], os.path.join(ROOT, "results", cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(E, "*_2026*"))):
        mf = os.path.join(d, "launch_manifest.json")
        if os.path.exists(mf):
            m = json.load(open(mf))
        elif os.path.basename(d).startswith("gpu_check"):
            m = {}
        else:
            continue
        run = os.path.basename(d)
        name = re.sub(r"_\d{8}_\d{6}$", "", run)
        jobs = m.get("jobs") or {}
        if any(j.startswith("dry-") for js in jobs.values() for j in js):   # launched by a hand-written combined job: real ids are in jobs/launched.jsonl
            jobs = {}
            for ln in open(os.path.join(ROOT, "jobs", "launched.jsonl")):
                rec = json.loads(ln)
                if os.path.abspath(rec.get("run_dir", "")) == os.path.abspath(d):
                    jobs = rec.get("jobs") or {}
        if not jobs and run.startswith("gpu_check"):   # the GPU check is not in a manifest: find it in the log name
            jobs = {"gpu_check": [re.search(r"_(\d+)\.out$", f).group(1) for f in glob.glob(os.path.join(d, "logs", "*.out"))]}
        for app, jids in jobs.items():
            for jid in jids:
                s = sacct(jid)
                done = sorted(glob.glob(os.path.join(d, app, "done_shard*.json")))
                gen = sum(json.load(open(f))["seconds"] for f in done) / 60 if done else None
                q = os.path.join(d, "analysis", "quality_report.md")
                replies = tokens = None
                if os.path.exists(q) and app != "gpu_check":
                    txt = open(q).read()
                    sec = txt.split(f"## {app}", 1)[-1].split("\n## ", 1)[0] if f"## {app}" in txt else ""
                    mm = re.search(r"(\d+) replies saved, (\d+) generated tokens", sec)
                    if mm:
                        replies, tokens = int(mm.group(1)), int(mm.group(2))
                wait = minutes(s.get("submit"), s.get("start")) if s.get("start") not in (None, "", "None", "Unknown") else None
                what = describe(name, m.get("args", {})) + (f" [{app}]" if len(jobs) > 1 else "")
                rows.append({"job": jid, "run": run, "app": app, "what": what,
                             "partition": s.get("partition", ""), "time_limit": s.get("timelimit", ""), "state": s.get("state", "?"),
                             "submitted": s.get("submit", ""), "started": s.get("start", ""), "queue_wait_min": wait,
                             "elapsed": s.get("elapsed", ""), "generation_min": gen, "replies": replies, "generated_tokens": tokens,
                             "flags": m.get("args", {}).get("extra", "")})
    rows.sort(key=lambda r: r["submitted"])
    json.dump(rows, open(os.path.join(out_dir, "jobs.json"), "w"), indent=1)
    lines = [f"# Jobs on {cfg['description'] or cfg['name']}", "",
             f"Generated by `scripts/jobs_summary.py` on {datetime.now():%Y-%m-%d %H:%M}. One row per Slurm job; times are cluster local time.",
             "*Queue wait* = submit to start. *Run time* = the whole job (model loading, generation, CodeQL, analysis). *Generation* = the time",
             "the model ran (from `done_shard*.json`). Run folders (logs, records, analysis) are in `runs/<run>/` when copied.", "",
             "| job | run | what | partition | state | submitted | queue wait | run time | generation | replies | tokens |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        el = r["elapsed"]
        if el and el != "00:00:00":
            h, mi, se = (el.split("-")[-1]).split(":")
            el = fmt_min(int(h) * 60 + int(mi) + int(se) / 60)
        else:
            el = ""
        tok = f"{r['generated_tokens'] / 1e6:.2f}M" if r["generated_tokens"] else ""
        lines.append(f"| {r['job']} | `{r['run']}` | {r['what']} | {r['partition']} | {r['state']} | {r['submitted'].replace('T', ' ')[:16]} "
                     f"| {fmt_min(r['queue_wait_min'])} | {el} | {fmt_min(r['generation_min'])} | {r['replies'] or ''} | {tok} |")
    def run_min(r):
        el = r["elapsed"]
        if not el or el == "00:00:00":
            return 0.0
        d, _, hms = el.rpartition("-")
        h, mi, se = map(int, hms.split(":"))
        return (int(d) if d else 0) * 1440 + h * 60 + mi + se / 60
    done = [r for r in rows if r["state"] == "COMPLETED" and r["generation_min"]]
    charged = sum(run_min(r) * (2 if "interactive" in r["partition"] else 1) for r in rows) / 60
    lines += ["", f"Totals: {len(done)} completed jobs with generation, {sum(r['generation_min'] for r in done) / 60:.1f} h of generation, "
              f"{sum(run_min(r) for r in rows) / 60:.1f} h of GPU run time; charged {charged:.1f} GPU-hours "
              "(run time; x2 on ghx4-interactive)."]
    open(os.path.join(out_dir, "JOBS.md"), "w").write("\n".join(lines) + "\n")
    print(os.path.join(out_dir, "JOBS.md"))
    if a.copy_runs:
        dst = os.path.join(out_dir, "runs")
        for d in sorted(glob.glob(os.path.join(E, "*_2026*"))):
            if not glob.glob(os.path.join(d, "*", "records_shard*.jsonl")) and not os.path.basename(d).startswith("gpu_check"):
                continue   # never ran (pending or cancelled)
            t = os.path.join(dst, os.path.basename(d))
            if os.path.exists(t):
                shutil.rmtree(t)
            gated = "--dataset" in json.dumps(json.load(open(os.path.join(d, "launch_manifest.json")))) if os.path.exists(os.path.join(d, "launch_manifest.json")) else False
            # runs_shard*.jsonl of dataset runs holds the dataset's own task text and code (SecCodePLT is gated): not copied
            shutil.copytree(d, t, ignore=shutil.ignore_patterns("codeql_work", "__pycache__", *(["runs_shard*.jsonl"] if gated else [])))
            print("copied", os.path.basename(d))


if __name__ == "__main__":
    main()
