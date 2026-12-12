"""Login-node launcher for one GEPA run (one GPU job): GEPA (system prompt on a single agent, then the debate message on the
panel), then the test arms written by gepa_panel.py on the 100-item test sample, then the debate-dynamics table of the panel
arms. Guide: docs/gepa_handover.md.

  python scripts/launch_gepa.py --config configs/gepa/healthcare.yaml --dry-run     # look at the sbatch first
  python scripts/launch_gepa.py --config configs/gepa/healthcare.yaml               # submit
  python scripts/launch_gepa.py --resume <run folder>                               # resubmit (finished work is reused)

The run folder is <experiments>/gepa_<name>_<timestamp>/ with gepa/ (scripts/gepa_panel.py output), test_single_bare/ and
test_single_tuned/, test_mas_prev_bare/, test_mas_prev_tuned/, test_mas_tuned/ (scripts/run_panel.py output: metrics.md,
decisions.jsonl, records), dynamics.md, slurm/ and logs/.
The OpenAI key is read inside the job from --key-file (default ~/.openai_key, chmod 600); it is never written into the sbatch
file. The job needs outbound HTTPS to api.openai.com from the GPU node (check: scripts/launch_mas_pipeline.py --gpu-check
prints "internet: yes/no").
"""
import argparse, json, os, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
import launch_mas_pipeline as LMP
from steering_agents import cluster as CL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="GEPA config (configs/gepa/*.yaml)")
    ap.add_argument("--name", help="run name (default: the config's file name)")
    ap.add_argument("--hours", type=int, default=None, help="time box (default 8; on --resume the original value)")
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--key-file", default="~/.openai_key", help="file holding the OpenAI API key (read inside the job)")
    ap.add_argument("--mtp", type=int, default=2, help="speculative decoding with the MTP head, as in the 2026-12 panel runs (0 = off)")
    ap.add_argument("--skip-test", action="store_true", help="only GEPA, no final test runs")
    ap.add_argument("--resume", default=None, help="existing run folder: resubmit it")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    LMP.CFG = CL.load(a.cluster)
    if a.resume:
        run = os.path.abspath(a.resume)
        old = json.load(open(os.path.join(run, "launch_manifest.json")))["args"]
        a.config, name, a.key_file, a.mtp, a.skip_test = old["config"], old["name"], old["key_file"], old["mtp"], old["skip_test"]
        a.hours = a.hours or old.get("hours")
    else:
        assert a.config, "--config is required"
        name = a.name or os.path.splitext(os.path.basename(a.config))[0]
        run = os.path.join(LMP.CFG["paths"]["experiments"], f"gepa_{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    a.hours = a.hours or 8
    for d in ("slurm", "logs"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    cfg = os.path.abspath(a.config)
    v = LMP.CFG["vllm"]
    eng = f"--max-model-len {v['max_model_len']} --max-num-seqs {v['max_num_seqs']}" + (f" --mtp {a.mtp}" if a.mtp else "")
    minutes = max(10, a.hours * 60 - 20)
    key = a.key_file.replace("~", "$HOME", 1) if a.key_file.startswith("~") else a.key_file
    lines = [
        f'[ -s "{key}" ] || {{ echo "missing OpenAI key file {key}"; exit 2; }}',
        f'export OPENAI_API_KEY="$(cat "{key}")"   # read at run time; the key is not stored in this file',
        f"timeout -s TERM {minutes}m python scripts/gepa_panel.py --config {cfg} --workdir {run}/gepa {eng}",
        'RC=$?; echo "gepa_panel exit code $RC (124 = hit the time box)"',
        '[ $RC -eq 0 ] || exit $RC']
    if not a.skip_test:
        lines += [
            "FAIL=0",
            "for ARM in single_bare single_tuned mas_prev_bare mas_prev_tuned mas_tuned; do",
            f"  [ -f {run}/gepa/${{ARM}}_config.yaml ] || continue",
            f"  python scripts/run_panel.py --config {run}/gepa/${{ARM}}_config.yaml --out-dir {run}/test_${{ARM}} "
            f"--max-model-len {v['max_model_len']} --max-num-seqs {v['max_num_seqs']}" + (f" --mtp {a.mtp} --mtp-fallback" if a.mtp else "")
            + ' || { echo "test run $ARM failed"; FAIL=1; }',
            "done",
            f"MAS=$(ls -d {run}/test_mas_* 2>/dev/null)",
            f"[ -z \"$MAS\" ] || python scripts/panel_dynamics.py $MAS --out {run}/dynamics.md || {{ echo 'dynamics failed'; FAIL=1; }}",
            "exit $FAIL"]
    jid = LMP.sbatch(run, f"gepa_{name}", "\n".join(lines), a.dry_run, hours=a.hours)
    mf = os.path.join(run, "launch_manifest.json")
    hist = json.load(open(mf)).get("launches", []) if os.path.exists(mf) else []
    json.dump({"kind": "gepa", "run": run, "cluster": LMP.CFG["name"], "jobs": {"gepa": [jid]},
               "args": dict(vars(a), name=name, config=cfg), "launches": hist + [{"time": time.ctime(), "job": jid}]},
              open(mf, "w"), indent=1)
    print(run)


if __name__ == "__main__":
    main()
