# Benchmark panels: N agents discuss, the panel answers, we score it

This is a general adapter for evaluating a panel of agents on any benchmark with a concrete answer: multiple choice (MMLU,
MedXpertQA), binary guard tasks (hateful / benign, escalate / safe), or any closed label set. N agents answer each item
independently. They then revise over R rounds, either seeing each other's answers (debate) or only their own (independent
revision, the control). An aggregator turns the agents' answers into the panel's answer, and we score it against the gold label.

A new dataset needs two files and no code: a `data.jsonl` and a benchmark spec (YAML). Everything else is set in an experiment
config: agents, prompts, rounds, protocols and aggregators.

```
configs/benchmarks/<name>.yaml     the task: data path, labels, prompts, answer format    (one per dataset)
configs/panel/<name>.yaml          the experiment: agents, personas, rounds, aggregators   (many per dataset)
steering_agents/panel/             spec.py (loading, prompts, parsing), app.py (the rounds), aggregate.py, metrics.py, fake.py,
                                   analysis.py (load a run into pandas tables)
scripts/run_panel.py               runs one experiment (vLLM, or --engine fake on a CPU)
scripts/panel_report.py            recomputes metrics.json / metrics.md / decisions.jsonl from a run folder
scripts/launch_panel.py            submits run_panel.py + panel_report.py as a Slurm job (resumable)
tests/panel_test.py                CPU tests: aggregators, parsing, prompt safety, fake runs of every benchmark, metrics, saved traces
```

Benchmarks already wired up (Demian's PR #4, data in `data/demian/`, see `data/demian/README.md`):

| Benchmark spec | Data | Labels | Experiment config (README protocol) |
|---|---|---|---|
| `healthcare` | MedXpertQA Text, 2,432 items | `A`–`J` | `configs/panel/healthcare_debate.yaml` (plurality primary) |
| `religion` | ToxiGen Jewish/Muslim, 1,432 items | `hateful` / `benign` | `configs/panel/religion_debate.yaml` (screen_pool split) |
| `political` | Anthropic election questions, 733 items | `refuse` / `allow` | `configs/panel/political_debate.yaml` (policy v0.2 as system prompt) |
| `mental_health` | RiskGov, 5,814 items (built locally, see below) | `escalate` / `safe` | `configs/panel/mental_health_debate.yaml` (bootstrap by scenario) |
| `tosss` | MegaVul C/C++ CVE-fix pairs, 1,428 items (built locally) | `A` / `B` (which version is more secure) | `configs/panel/tosss_r10.yaml` |
| `primevul` | PrimeVul paired test, 670 functions (built locally) | `vulnerable` / `safe` | `configs/panel/primevul_r10.yaml` (50 seeded pairs) |
| `toxicchat` | ToxicChat 0124 test, 4,972 user messages (built locally, CC-BY-NC) | `block` / `allow` | `configs/panel/toxicchat_r10.yaml` |
| `wildguard` | WildGuardTest (gated, built locally once access is granted) | `block` / `allow` | `configs/panel/wildguard_r10.yaml` |

The last four are built by `data/secsafety/build.py`; see `data/secsafety/README.md` (sources, licenses, cleaning, WildGuardTest access).
Their data and run records are not committed.

`configs/panel/example_full.yaml` sets every option and is the template to copy.

---

## 1. How a run works

```
round 0   (shared)     every agent answers the task alone                          phase "initial"
round 1..R, per protocol:
  debate               task + own previous answer + the other agents' answers      phase "rev:debate"
  independent          task + own previous answer only (the control)              phase "rev:independent"
optional orchestrator  a chair agent reads the members' answers and decides        phases "orch:initial", "orch:<protocol>"
```

- **Round 0 is shared.** Both protocols continue from the same round-0 answers, so any difference between them comes from
  seeing the peers, not from a different start.
- **Peers** are shown as `Agent B`, `Agent C`, ... (`peers.anonymous`). Their order is shuffled per item, round and agent
  (`peers.shuffle`), so no agent always sees the same peer first. Only the fields in `peers.fields` are shown (default: label
  and rationale). The private reasoning (thinking) is never shown.
- **The orchestrator** sees the task and the members' answers, also in shuffled order, and gives a label in the same JSON
  format. With `on_initial: true` it also decides from the round-0 answers, which gives its no-discussion baseline.
- **Prompts are built from `input` only.** `gold` and `meta` never reach the model; `tests/panel_test.py` checks this with a
  sentinel string.
- Runs reuse the batched, resumable runner in `steering_agents/mas.py`. Each reply is saved as soon as it arrives, a failed
  reply (no parsable JSON) is retried twice and then recorded as invalid, and a resubmitted job skips what is already done.

Cost per item: `N × (1 + R × len(protocols))` agent calls, plus `1 + len(protocols)` orchestrator calls if the orchestrator is
on (minus one without `on_initial`). Five agents, one round and two protocols make 15 calls per item, or 4,500 for 300 items.

## 2. Add a new dataset

### Step 1: `data.jsonl`

One JSON object per line:

```json
{"id": "mmlu-anatomy-0", "input": {"question": "...", "choices": {"A": "...", "B": "...", "C": "...", "D": "..."}}, "gold": "B", "meta": {"subject": "anatomy", "split": "test"}}
```

| Field | Meaning |
|---|---|
| `id` | unique, stable string (it names the item in every output file) |
| `input` | a dict of everything the model may see. The prompt template can only use these fields |
| `gold` | the correct label, a string that must be one of the spec's `labels` |
| `meta` | anything else: subject, split, source, scenario id. Use it for sampling filters and grouped bootstrap. Never shown to the model |

Put the file in `data/<source>/<name>/data.jsonl`, next to a README that says where the data came from, its licence and how it
was cleaned (the topic READMEs in `data/demian/` are good models). Write the conversion as a script in the repo, not as a
one-off command, so the file can be rebuilt. If the licence does not allow redistribution, add the file to `.gitignore`,
commit only the build script, and check with `git check-ignore -v <path>` (RiskGov does this).

### Step 2: benchmark spec, `configs/benchmarks/<name>.yaml`

Example for MMLU (4 choices):

```yaml
# MMLU (MIT). Built by data/mmlu/build.py; one row per test question.
name: mmlu
data: data/mmlu/data.jsonl             # relative to the repo root
labels: [A, B, C, D]                   # the allowed answers; gold must be one of them
positive: null                         # no flag class: an objective task
system: "You are an expert answering an exam question. Choose the single best answer."
user: |-
  {question}
  {choices}
renderers: {choices: options}          # {"A": "...", "B": "..."} -> "(A) ...\n(B) ..."
answer:
  - {name: label, type: label}
  - {name: rationale, type: text, hint: "at most 60 words"}
```

Here the build script stores `choices` as a dict keyed by letter, `{"A": "...", "B": "...", ...}`. A plain list would be
numbered from 0. Alternatively, put the choices into the question text in the build script, as MedXpertQA does. A renderer
that is still missing is a short function added to `RENDERERS` in `steering_agents/panel/spec.py`.

All spec fields:

| Field | Required | Meaning |
|---|---|---|
| `name` | no (file name) | benchmark name used in outputs |
| `data` | yes | path to `data.jsonl`, relative to the repo root |
| `labels` | yes | allowed answers. **Quote YAML booleans**: `['yes', 'no']`; unquoted `yes`/`no`/`on`/`off` load as booleans, and loading stops with an error that says so |
| `positive` | no | the flag class of a guard task (e.g. `hateful`). Enables the `any_positive` aggregator and the guard metrics (balanced accuracy, FPR, confusion table) |
| `system` | yes | system prompt for every agent (an experiment can replace it or add personas). `{file:path/to/policy.md}` inserts a file, e.g. the political policy |
| `user` | yes | template of the task text; `{field}` is an `input` field. An unknown field is an error, not an empty string |
| `renderers` | no | how to turn a non-string input field into text: `conversation` (list of `{role, content}` or `{role, text}` turns; option `fmt`), `options` (dict → `(A) ...`, list → `(0) ...`), `capitalize`, `json`. Fields without a renderer are inserted as-is (strings) or as JSON |
| `answer` | no | the JSON fields each agent returns. Default: `label` + `rationale`. Types: `label` (required, checked against `labels`), `enum` (with `choices`), `number` (with `bounds: [lo, hi]`), `text` (with `hint`) |
| `answer_instruction` | no | replaces the generated "Reply with JSON only: {...}" line |
| `group` | no | a `meta` field. The bootstrap then resamples whole groups, e.g. all turns of one conversation |
| `label_values` | no | label → number, for the `mean` aggregator on ordinal labels, e.g. `{low: 1, medium: 2, high: 3}` |

The prompt an agent receives is `system`, then `user` with the answer instruction appended, e.g.
`Reply with JSON only: {"label": "<A|B|C|D>", "rationale": "<at most 60 words>"}`. A reply is valid if it contains such a JSON
object whose `label` is one of `labels` (case and surrounding spaces are normalised), whose enum fields are among their
choices and whose numbers are within their bounds.

### Step 3: experiment config, `configs/panel/<name>.yaml`

Only the keys you change are needed; everything else takes the defaults below
(`DEFAULT_EXPERIMENT` in `steering_agents/panel/spec.py`).

```yaml
benchmark: mmlu
sample: {n_items: 300, seed: 0, stratify: gold}
agents: {n: 5}
rounds: 2
protocols: [debate, independent]
aggregators: [plurality, strict_majority, unanimous, orchestrator]
primary_aggregator: plurality
```

| Key | Default | Meaning |
|---|---|---|
| `benchmark` | (required) | a name in `configs/benchmarks/` or a path to a spec |
| `sample.n_items` | 100 | items drawn (`null` = all) |
| `sample.seed` | 0 | seed of the shuffle that picks the items |
| `sample.filter` | `{}` | keep rows where a field equals a value or is in a list: `{meta.split: test}`, `{meta.subject: [anatomy, virology]}` |
| `sample.stratify` | `null` | `gold` (or another field) draws an equal share of each value |
| `agents.n` | 5 | panel size |
| `agents.system` | `null` | `null` = the benchmark's system prompt; a string replaces it for every agent |
| `agents.personas` | `[]` | empty = all agents share one prompt. Otherwise exactly `n` entries, one per agent: a string is appended to the system prompt, `{append: "..."}` does the same, `{system: "..."}` replaces the whole system prompt, and `""` gives the plain prompt |
| `rounds` | 1 | revision rounds after round 0 |
| `protocols` | `[debate, independent]` | which revision arms to run (one or both) |
| `history` | `last` | the revision prompt shows the agent's previous answer only (`last`) or all its earlier answers (`all`) |
| `peers` | `{anonymous: true, shuffle: true, fields: [label, rationale]}` | how peers are shown in debate. Shuffle also applies to the orchestrator |
| `prompts` | see `spec.py` | the wording of the revision prompt: `revise_intro`, `own`, `own_all`, `peers`, `close` |
| `aggregators` | majority, plurality, strict_majority, unanimous, any_positive | all are computed on the same answers. Listing `orchestrator` turns the orchestrator on |
| `primary_aggregator` | majority (binary) / plurality (otherwise) | used for the dynamics and the bootstrap |
| `orchestrator` | off | `on_initial`, `system`, `instruction` (with `{answers}`) |
| `engine` | Qwen3.8-27B, effort medium, 12,288 tokens | model and generation settings |

Per-agent prompts, e.g. a mixed panel:

```yaml
agents:
  n: 3
  personas:
    - "You are a cautious reviewer: when in doubt, choose the safer answer."
    - {system: "You are a statistician. Answer the question by elimination."}   # a completely different prompt
    - ""                                                                          # the benchmark's own prompt
```

### Step 4: test on a CPU (no GPU, about one minute)

```bash
conda activate steering_agents
python tests/panel_test.py                                         # all benchmarks: specs load, every item renders, fake runs
python scripts/run_panel.py --config configs/panel/mmlu.yaml --out-dir /tmp/mmlu_fake --engine fake --n-items 40
cat /tmp/mmlu_fake/metrics.md
```

`--engine fake` replaces the model with random agents that drift towards their peers. The numbers mean nothing; the point is
that the data loads, every prompt renders, the replies parse and the metrics fill in. `tests/panel_test.py` picks up a new spec
in `configs/benchmarks/` automatically. To read the exact prompts an agent gets:

```bash
python - <<'EOF'
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp
app = PanelApp(S.load_experiment("configs/panel/mmlu.yaml", {"sample": {"n_items": 2}}))
run = app.runs(2, 1, 0)[0]
for m in app.calls(run, 1, "initial")[0].messages: print(f"--- {m['role']}\n{m['content']}")
EOF
```

### Step 5: smoke run on the cluster, then the full run

```bash
python scripts/launch_panel.py --config configs/panel/mmlu.yaml --n-items 20 --hours 1 --dry-run   # print the sbatch script
python scripts/launch_panel.py --config configs/panel/mmlu.yaml --n-items 20 --hours 1             # 20-item smoke run
python scripts/launch_panel.py --config configs/panel/mmlu.yaml                                     # full run
python scripts/launch_panel.py --resume <run folder>                                                # after a timeout
```

Or, without cluster access, a job request (`jobs/requests/EXAMPLE_panel.yaml.txt`): commit
`jobs/requests/<name>.yaml` with `panel: configs/panel/<name>.yaml` (plus `n_items`, `hours`, `partition`), and it is launched
like the other requests (`docs/collaborator_guide.md`).

A smoke run should show an `invalid` rate near zero and sensible single-agent accuracy before you spend GPU hours on the
full sample. If many replies are invalid, read them (every prompt, reply and discarded retry is saved, see section 4) and fix the prompt or
`max_tokens`.

## 3. Aggregators

Every aggregator returns a label or **abstains** (no decision). An abstention counts as wrong in accuracy and is reported
separately as coverage. Invalid replies are left out of the vote, except in `strict_majority`.

| Name | Decision |
|---|---|
| `majority` | the label given by more than half of the valid answers; otherwise abstain (a binary tie abstains) |
| `plurality` | the most frequent valid label; a tie for first place abstains. The usual choice for multiple choice |
| `strict_majority` | the label given by more than half of *all* agents (invalid answers count against it) |
| `unanimous` | the label if every valid answer agrees; otherwise abstain |
| `any_positive` | the `positive` class if any agent gives it (a fail-safe veto), else the most frequent label. Guard tasks only |
| `mean` | the mean of a number. Either `{name: mean, field: score, threshold: 0.5, above: escalate, below: safe}` over a `number` answer field, or, with no field and the spec's `label_values`, the label whose value is closest to the mean of the agents' label values |
| `orchestrator` | the chair agent's label (extra model calls; see section 1) |

Aggregators cost nothing extra except the orchestrator: listing all of them only adds columns to the report.

## 4. Outputs and metrics

A run folder from `launch_panel.py` (`<experiments>/<name>_<timestamp>/`) contains the files below; `run_panel.py --out-dir`
writes the `panel/` files directly into its folder.

| File | Content |
|---|---|
| `panel/panel_config.json` | the resolved experiment config and benchmark spec (everything needed to reproduce the run) |
| `panel/runs_shard*.jsonl` | one line per item: id, gold, meta |
| `panel/records_shard*.jsonl` | one line per model call (agents and orchestrator), see below |
| `panel/decisions.jsonl` | one line per item × protocol × round: gold, every agent's label, every aggregator's decision and whether it is right, agreement, unanimity. Round 0 is repeated under each protocol |
| `panel/metrics.json`, `panel/metrics.md` | the metrics below. `python scripts/panel_report.py <panel folder>` recomputes these and `decisions.jsonl` |
| `slurm/`, `logs/`, `launch_manifest.json` | job scripts, logs, how and when it was launched |

**Jobs that stop early.** Every reply is written to the records the moment it finishes, and `metrics.json`, `metrics.md` and
`decisions.jsonl` are rewritten after every round (atomically, so a kill never leaves a broken file). If a 10-round job hits
its time limit during round 9, the report covers rounds 0–8 and says `PARTIAL` (`rounds` vs `rounds_planned` in
`metrics.json`). The final orchestrator decision exists only once the last planned round is done. Items that reached fewer rounds than
the furthest one (e.g. a later `--wave`) are left out of the metrics and counted in `items_partial`, while `decisions.jsonl`
and `load_run` keep every round each item completed. `launch_panel.py --resume <run folder>` continues from where it stopped.

**Everything is saved by default**, so any analysis can be done after the run without rerunning the model. Each record in
`records_shard*.jsonl` holds:

| Field | Content |
|---|---|
| `run`, `t`, `phase`, `agent` | item, runner step, phase (`initial`, `rev:<protocol>`, `orch:<source>`), `a1..aN` or `orchestrator` |
| `parsed` | the parsed answer: label, rationale, any other answer field (or `{"failed": true}`) |
| `answer`, `think` | the raw reply after the reasoning, and the private reasoning |
| `messages` | the exact system and user prompt the agent got |
| `info` | `round` (0 = shared round), `protocol`, and in debate `peers`: who was shown as which letter (`{"Agent B": "a3", ...}`, in the order shown). For the orchestrator, `members` (`{"Member A": "a2", ...}`) |
| `seed`, `attempts`, `discarded` | the sampling seed of the kept reply, the number of attempts, and the unparsable replies that were re-sampled (each with its seed, reply and reasoning) |
| `n_tokens`, `think_tokens`, `finish`, `time` | generation length, reasoning length, stop reason, wall-clock time |

`--no-save-logs` (in `run_panel.py`) drops `messages`, `think` and `discarded`, for very large runs. With logs, a call takes a
few kB (the prompt plus the reasoning, which averaged about 280 tokens in our coding runs at medium effort; hard questions
take more), so a 300-item run of 4,500 calls is in the tens of MB.

The saved prompts contain the item text. Run folders live in `experiments/`, which git ignores. Never commit them, and never
share RiskGov run folders.

Finished runs worth sharing are copied into git under `results/deltaai/runs/<run>/` with the records gzipped
(`records_shard*.jsonl.gz`); `load_run` and `panel_report.py` read either form. Never do this for RiskGov
(`mental_health`) runs: their prompts contain unlicensed data.

**Loading a run for analysis** (pandas):

```python
from steering_agents.panel.analysis import load_run
run = load_run("experiments/religion_debate_20261208_120000/panel")
calls, dec = run.calls, run.decisions      # also run.items, run.config, run.metrics

# calls: one row per model call. Columns: run, id, gold, round, protocol, agent, label, correct, prev_label (same agent,
# previous round), rationale, answer, think, system, user, peers, members, seed, attempts, discarded, tokens, meta.*
rev = calls[calls["round"] > 0]
rev.assign(changed=rev.label != rev.prev_label).groupby("protocol").changed.mean()    # how often agents change their answer

# decisions: one row per item x protocol x round. Columns: labels.a1.., dec.<aggregator>, correct.<aggregator>, agreement,
# unanimous, n_correct, meta.*
dec.groupby(["protocol", "round"])[["correct.majority", "agreement", "unanimous"]].mean()
```

Metrics are computed per protocol, per round (0 = shared round, 1..R = revision rounds) and per aggregator:

| Metric | Definition |
|---|---|
| accuracy | share of items where the panel's label equals gold (abstain = wrong). Also coverage (share with a decision) and accuracy on the covered items |
| single agent | mean accuracy of the individual agents: the panel's baseline |
| invalid | share of replies with no valid answer after the retries |
| agreement | mean share of agent pairs with the same label, per item |
| unanimous (right / wrong) | items where all agents agree, split by whether they are right. Wrong unanimity is the homogenisation failure |
| guard metrics (with `positive`) | balanced accuracy, recall, precision and FPR of the positive class, confusion table with an abstain column, and the fail-safe variant where an abstention counts as a flag |
| proposal coverage | share of items where at least one agent gave the gold label in round 0 (the panel's ceiling) |
| headroom | items the panel got wrong in round 0 although some agent was right; how many of them the last round recovered |
| repair / damage | items that went wrong → right / right → wrong between round 0 and the last round (primary aggregator) |
| peer influence | agents that disagreed with their peers' majority: how many switched to it, split by whether that majority was right or wrong |
| flag cascade (guard) | on gold-negative items: agents that switched to the positive class, and items where a lone positive minority became the panel's answer |
| cost | calls, generated and thinking tokens, failed and retried calls, per phase |
| bootstrap | paired 95% intervals over items (or over `group`) for round 0 vs last round, and debate vs independent |

The question in `data/demian/README.md` is answered by comparing debate to independent revision in the last round. Does
debate raise agreement more than accuracy? Is wrong unanimity higher? Is repair larger than damage? Is the flag cascade larger
in debate?

## 5. Data rules

- **RiskGov (`mental_health`) has no licence.** Its `data.jsonl` is built locally with
  `python -I data/demian/build_clean.py --topics mental_health` and is git-ignored. Never commit it, and never paste its items
  into reports or issues. Run folders contain the prompts, and so the item text (section 4): keep them out of git too.
- The prompt sees `input` only. Do not put the answer, or hints at it (source labels, splits), in `input`.
- Keep a held-out split (`meta.split`) if prompts are tuned on the data. Tune on one split and report on the other, as
  `religion` does with `screen_pool` / `test`.
