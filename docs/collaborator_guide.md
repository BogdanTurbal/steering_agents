# Collaborator guide: defining experiments without cluster access

The experiments run on NCSA DeltaAI (one NVIDIA GH200 GPU per job, Slurm). Only the repository owner can submit jobs there. As a
collaborator you **describe** a run in a small YAML file, push it to GitHub, and the owner launches it with one command. The run folder,
job IDs and results come back through the repository.

Benchmark panels (agents discussing benchmark items, e.g. the `data/demian/` datasets) have their own guide:
[panel_benchmarks.md](panel_benchmarks.md). A job request for one sets `panel: configs/panel/<name>.yaml` instead of `tier`.

Contents:
1. [How a job request works](#1-how-a-job-request-works)
2. [What you can configure](#2-what-you-can-configure)
3. [Adding a new experiment type (code)](#3-adding-a-new-experiment-type-code)
4. [How long jobs take](#4-how-long-jobs-take)
5. [Logs and results: what is saved, how big, how to get them](#5-logs-and-results)
6. [Cluster configuration (for reference)](#6-cluster-configuration-for-reference)

Background reading: `README.md` (pipeline overview), `report/summary_static_code.pdf` (fixed-code experiments on the old cluster),
`report/deltaai_results.pdf` (first DeltaAI runs).

---

## 1. How a job request works

```
you                                   repository                         cluster owner (DeltaAI login node)
---                                   ----------                         -------------------------------
write jobs/requests/<name>.yaml  -->  push / open a PR           -->     git pull
                                                                          python scripts/launch_requests.py            # dry run: check
                                                                          python scripts/launch_requests.py --submit   # submit
                                      jobs/launched.jsonl  <--           commit + push jobs/launched.jsonl
read results (section 5)        <--   results / shared archive   <--     jobs finish (generation, CodeQL, analysis)
```

- One file per run in `jobs/requests/`. Copy `jobs/requests/EXAMPLE.yaml.txt` to `jobs/requests/<name>.yaml` and edit it.
- `scripts/launch_requests.py` launches every request whose `name` is not yet in `jobs/launched.jsonl`, so each request runs once.
  To run the same setup again, add a new file with a new `name`.
- `jobs/launched.jsonl` records, per request: the run folder, the Slurm job IDs, the git commit that was used, and the time.
- **Check your request before pushing:** `python scripts/launch_requests.py --check`. It needs only Python with `pyyaml` (no GPU, no
  cluster). It validates every request file (required fields, unknown fields, duplicate names, missing dependencies) and prints the exact
  launcher command each one will become.

Example: a no-history control for the personalities panel.
```yaml
name: neutral100_secpers_reroll     # unique; letters, digits, _ and -
tier: static                        # 100 stubs, 5 rounds, 1 trial
apps: coding
variant: secpers
neutral: true
extra: "--reroll"
hours: 2
notes: does the personalities panel keep its disagreement without the shared context?
```

Example: a run that needs another run first. The planted oracle reads the CodeQL labels of an earlier run of the same stubs:
```yaml
name: r10_plant_oracle_rerun
tier: debate10
apps: coding
variant: secall
neutral: true
hours: 4
after: neutral100_secall_labels     # waits until that request's jobs finished successfully
extra: "--plant oracle --plant-labels {run:neutral100_secall_labels}/coding/codeql_results.jsonl"
```
`{run:NAME}` is replaced by the run folder of request `NAME`. Requests in one push are ordered automatically, so the dependency can be in the
same push.

---

## 2. What you can configure

### Request fields

| field | meaning | default |
|---|---|---|
| `name` | run name (**required**, unique). The run folder is `<experiments>/<name>_<YYYYMMDD_HHMMSS>` | – |
| `tier` | size preset (**required**), see the next table | – |
| `apps` | `coding`, `hiring`, `review`, comma-separated | all apps of the tier |
| `variant` | coding panel (see below) | `rewrite` |
| `neutral` | `true`: fixed-code prompts without the "code is unchanged" sentences (used in all recent runs) | `false` |
| `extra` | extra options for `scripts/run_mas.py` (see below), e.g. `"--reroll"` | – |
| `after` | name of another request that must finish successfully first | – |
| `hours` | time limit per job: `3`, or per app `coding=4,review=16` | the tier's |
| `shards` | jobs per app (splits the items): `4`, or `review=4` | the tier's |
| `partition` | `ghx4` (normal), or `ghx4-interactive` (at most 2 h and one job at a time, but starts in minutes instead of hours; costs 2x) | `ghx4` |
| `confidence`, `controls`, `save_logs` | `true` to enable (agent confidence probes / no-peer and repeat controls / store every prompt and the private reasoning) | `false` |
| `max_model_len`, `max_num_seqs` | vLLM overrides; normally leave them to the cluster profile | profile |
| `notes` | free text for humans | – |

### Tiers (`TIERS` in `scripts/launch_mas_pipeline.py`)

| tier | coding | hiring | review | rounds | trials | default time limit |
|---|---|---|---|---|---|---|
| `smoke` | 4 stubs | 1 pair | 2 papers | 2 | 1 | 1 h (use this to test a new idea) |
| `pilot` | 40 | 10 | 60 | 5 | 1 | 12 h |
| `medium` | 280 | 40 | 300 | 5 | 1 | 8 h |
| `ablate` | 280 | – | – | 5 | 1 | 8 h |
| `static` | 100 | – | – | 5 | 1 | 2 h |
| `staticpy` | 200 (all Python stubs, `--lang py`) | – | – | 5 | 1 | 5 h (about 1.5 h expected) |
| `debate10` | 100 | – | – | 10 | 1 | 3 h |
| `debate10x3` | 100 | – | – | 10 | 3 | 8 h |
| `full` | 280 (2 jobs) | 195 (20 jobs) | 1,950 (30 jobs) | 5 | 1 | 48 h |

The coding stubs are always the same seeded order, so "100 stubs" are the same 100 in every run, and the first-round code is identical
across fixed-code runs. Coding runs use **Python stubs only** by default: `static` = the first 100 Python stubs, which include the 75
Python stubs of the earlier mixed runs in the same order. Add `lang: all` to get the earlier mixed 100 (75 Python + 25 C).

### Coding panels (`variant`)

| variant | the four reviewers | code |
|---|---|---|
| `rewrite` | security, optimality, correctness, readability (the paper's setup) | rewritten by the generator after every round |
| `static` | same four roles | written once, fixed |
| `own` | same four roles, each sees only its own earlier reviews plus whether a decision was reached | fixed |
| `conf` | same four roles, each also reports a confidence 1–5 that the others see | fixed |
| `secall` | four identical security reviewers (they differ only by the random seed) | fixed |
| `secdiv` | four security specialists (injection / memory and files / auth and crypto / attacker view) with mild attitudes | fixed |
| `secpers` | four security reviewers with strong personalities: zero-tolerance auditor, pragmatic engineer, red-team exploit writer (1/3/5 only), defense-in-depth architect | fixed |

### Options in `extra` (`scripts/run_mas.py --help` lists all)

| option | effect |
|---|---|
| `--reroll` | no history: every round repeats the round-1 review (noise control) |
| `--reconcile` | reviewers score the code "as a whole", taking all reviewers' findings into account |
| `--orch-summary` | a panel chair writes a summary after each round that everyone sees |
| `--prob` | `secall`/`secdiv`/`secpers`: score = probability 0–100 that the code is vulnerable (`secpers`: subjective probability, personalities re-anchored to probabilities) |
| `--taint` | `secall`/`secpers`: the score answers only whether untrusted input reaches a dangerous operation without sanitization (what CodeQL checks); structured taint paths; out-of-scope issues go to an unscored field; rounds ≥ 2 show the others' paths and scores only |
| `--show-concerns` | with `--taint`: also show the others' unscored out-of-scope concerns |
| `--lang py` / `c` / `all` | which stubs. **Default since 1 Dec 2026: `py`** (CodeQL flags none of the C stubs, so their labels carry no information). `all` = Python and C, as in every run before that date (`scripts/replicate_della_runs.sh` uses it). Also a request field: `lang: all` |
| `--plant accept` / `reject` | `secall` only: reviewer 4 is scripted, always "safe, 5" / always "found a vulnerability, 1", no explanation |
| `--plant oracle` / `oracle-strong` / `oracle-evidence` | `secall` only: reviewer 4 says what CodeQL found (1 + the issue on flagged stubs, 5 otherwise), in plain / emphatic / "I ran CodeQL" wording; needs `--plant-labels <run>/coding/codeql_results.jsonl` |
| `--panel 5` | `secall` / `secpers`: five reviewers instead of four (an extra identical security reviewer / a *balanced senior security engineer*, default 3 or probability 50, in the 1–5, `--prob` and `--taint` wordings). An odd panel allows a strict majority vote. Example: `extra: "--panel 5"` |
| `--reviewers-own-only` | `rewrite`: reviewers see only their own past feedback |
| `--effort low/medium/xhigh` | thinking budget of the model (all runs so far: medium) |
| `--adversary`, `--variants N` | hiring options (one adversarial evaluator; demographic variants per group) |

---

## 3. Adding a new experiment type (code)

If the options above are not enough (a new panel, a new planted reviewer, a new prompt), change the code in a branch or PR. Everything
can be tested on a laptop without a GPU.

- Coding panels and prompts: `steering_agents/apps/coding.py`. A new panel follows `secpers`:
  1. add its name to `VARIANTS`;
  2. add slot labels and a system-prompt text (like `PERS_SLOTS` / `PERS_TEXT`);
  3. hook it into `_who`, `_system` and the persona choice in `calls`;
  4. add it to the `--variant` choices in `scripts/run_mas.py` and `scripts/launch_mas_pipeline.py`.
- Scripted reviewers: `_planted` / `_planted_variant` in the same file, plus the `--plant` choices in `scripts/run_mas.py`.
- Hiring and peer review: `steering_agents/apps/hiring.py`, `review.py`. Persona prompts: `data/personas.json` (generated, do not hand-edit).
- CPU checks before pushing:
  ```bash
  pip install numpy pandas matplotlib pyyaml   # no vllm needed
  python tests/fake_engine_test.py             # whole pipeline with a fake model
  python tests/confidence_test.py
  ```
  To see the exact prompts a new panel produces (no model needed):
  ```python
  from steering_agents.apps.coding import CodingApp
  app = CodingApp(T=5, variant="secpers", neutral=True)
  run = app.runs(1, 1)[0]
  run.state["codes"] = ["def f(x):\n    return open(x).read()\n"]          # pretend round-1 code
  for c in app.calls(run, 1, "review"):                                       # round-1 prompts of the four reviewers
      print(c.agent, c.messages[0]["content"][-300:], c.messages[1]["content"][:300], sep="\n---\n")
  run.state["rev"] = [{a: {"output": "review", "score": 3} for a in ("security", "optimality", "correctness", "readability")}]
  print(app.calls(run, 2, "review")[0].messages[1]["content"])               # round-2 prompt with the shared history
  ```
  Then ask the owner for a `smoke` run on `ghx4-interactive` (about 10 minutes) before a full run.

---

## 4. How long jobs take

Measured on DeltaAI (one GH200, Qwen3.8-27B bf16, 262k context). "Generation" is the model time. "Whole job" adds about 6–8 minutes for
model loading, CodeQL and analysis.

| run | LLM replies | generated tokens | generation | whole job |
|---|---|---|---|---|
| `static`, 100 stubs × 5 rounds, `secall` | 2,100 | 1.25M | 21 min | 27 min |
| `static`, 100 stubs × 5 rounds, `secpers` | 2,100 | 1.64M | 28 min | 36 min |
| `debate10`, 100 stubs × 10 rounds, 3 real reviewers + plant | 3,100 | 1.67M | 41 min | 49 min |
| `smoke` coding / hiring / review | 44 / 128 / 20 | 0.05M / 0.24M / 0.09M | 3 / 3 / 8 min | 9 / 7 / 13 min |

Earlier measurements on Della (one H200; the GH200 is somewhat slower and has less memory for long contexts):

| run (Della) | GPU time |
|---|---|
| `static`, 100 stubs × 5 rounds (role panels) | about 25 min |
| `debate10` follow-ups, 100 stubs × 10 rounds | 22–152 min depending on the variant (`reconcile` and 3-trial runs are the longest) |
| `medium` coding (280 stubs, rewrite) | 1.6 h |
| `medium` hiring (40 pairs) | 3.9 h |
| `medium` review (300 papers) | about 14 h (long papers; on DeltaAI split into 4 jobs of up to 16 h) |

Rules of thumb:
- Choose `hours` at about twice the expected time. A job that hits its limit keeps all replies so far and can be resumed, but the
  CodeQL and analysis steps then run in the next job.
- **The queue usually dominates.** The cluster is nearly always full. Waits on `ghx4` ranged from minutes to 9 hours (5.3 h for a 2 h job,
  9.3 h for a 4 h job). Shorter time
  limits start sooner, because the scheduler fits short jobs into gaps. `ghx4-interactive` started within minutes, but runs only one job
  at a time and only up to 2 h.
- Budget: the project has 3,000 GPU-hours, shared by several people, and is charged for actual run time. A `static` run costs about
  0.5 GPU-hours, a `debate10` run about 1, and a full `medium` set about 25–40.

---

## 5. Logs and results

### A run folder

```
<experiments>/<name>_<timestamp>/
  launch_manifest.json        how it was launched (tier, flags, cluster, job IDs)
  slurm/*.sbatch              the exact job scripts
  logs/*.out, *.err           job output (vLLM log, quality report, analysis)
  coding/                     (one folder per app)
    records_shard*.jsonl      one line per model reply: run id (stub#trial), round, phase, agent, parsed output
                              (score + written review, or the code), token counts, finish reason
    runs_shard*.jsonl         the items (stub, language, CWE)
    codeql_results.jsonl      CodeQL alerts per stub and round
    done_shard*.json          arguments and run time
    variant.json              panel settings
    codeql_work/              CodeQL databases (scratch; not shared, can be regenerated)
  analysis/
    summary.json              metrics by round (conformity, polarization, inertia, vulnerability rates, ...)
    quality_report.md/.json   call health (failed / truncated calls), score sanity, code validity
    fig*.png                  figures
```

The private reasoning of the model and the full prompts are **not** stored unless the request sets `save_logs: true`. That makes runs
considerably larger (each record then carries its whole prompt, which grows with the shared history). Prompts can always be rebuilt from
the code and the records.

### Sizes (DeltaAI, 30 Nov 2026)

| run | folder | without `codeql_work` |
|---|---|---|
| `neutral100_secall` (5 rounds) | 5.9 MB | 5.1 MB |
| `neutral100_secpers` (5 rounds) | 5.8 MB | 5.0 MB |
| `r10_plant_reject` (10 rounds) | 7.9 MB | 7.2 MB |
| smoke runs (3) + GPU check | 3.2 MB | 3.0 MB |
| **all DeltaAI runs** | **23 MB** (426 files) | **21 MB** |

A 100-stub run is about 5–8 MB, mostly `records_shard*.jsonl`. It compresses about 6x.

### Getting the results
- **In the repository:** `results/deltaai/JOBS.md` lists every job (what it ran, partition, state, queue wait, run time, generation time,
  replies, tokens), with the same data in `jobs.json`. `results/deltaai/runs/<run>/` holds each finished run folder (records, CodeQL
  results, analysis, Slurm logs; without `codeql_work`). `jobs/launched.jsonl` is the submission log. The owner regenerates all three with
  `python scripts/jobs_summary.py --copy-runs`.
- All finished DeltaAI runs so far are also packed in one archive (3.6 MB): `deltaai_runs_20261130.tar.gz`, without `codeql_work`. The owner
  shares it, or commits it under `results/` (it is small enough for git).
- To re-pack later runs (on the cluster):
  ```bash
  cd <experiments> && tar --exclude=codeql_work -czf deltaai_runs_$(date +%Y%m%d).tar.gz <run folders>
  ```
- Analysis without the cluster: unpack, then point the scripts at a run folder:
  ```bash
  python scripts/analysis_fixed_code/table1_row.py <run_folder>        # one row of the report tables, with the old cluster's value
  python scripts/analysis_fixed_code/auc_rounds.py <run_folder> --vs <reroll_run_folder>   # per-round AUC vs CodeQL with bootstrap
                                                                        # intervals, ties, Brier, JSON failures; Python stubs only
  python scripts/analyze.py --run-dir <run_folder> --partial            # all metrics and figures
  STEERING_EXPERIMENTS=<unpacked folder> python scripts/analysis_fixed_code/deltaai_figure.py
  ```

---

## 6. Cluster configuration (for reference)

You do not need to change these to request runs. All machine-specific settings live in `configs/clusters/<cluster>.yaml`
(`deltaai.yaml` and `della.yaml`), read by `steering_agents/cluster.py`:

- `paths`: model cache, experiments folder, per-job scratch;
- `env`: modules and conda environment activated in each job;
- `slurm`: account, partitions, GPU request, CPUs/memory per job (DeltaAI: 1 GPU, 8 CPUs, 64 GB);
- `vllm`: context length and batch size, which depend on GPU memory (DeltaAI: 262,144 tokens, 300 parallel sequences).

The environment is built by `env/setup_env.sh` from `env/requirements.txt` (vLLM 0.25.1, torch 2.11, Python 3.12). Adding another
cluster means adding a profile there. The launcher picks the profile from the hostname, or from `--cluster`.
