# GEPA prompt tuning: handover

For Bohdan. Everything is implemented and tested; what is left is setup on the cluster and launching the jobs. Background and
the reasons behind each choice: `notes/overalignment_proposal.md` (sections 2-5).

## For humans (read this first, 1 minute)

**First action now (2 min):** `git pull && git checkout gepa-prompt-tuning && python tests/gepa_panel_test.py`. It should print
`all GEPA tests passed`.

**What this is:** GEPA rewrites our prompts and keeps the rewrites that score better. Mainly the task prompt for a single agent,
then the debate message for the 5-agent panel. The code is done and tested; you set it up on Della and press go.

**Your whole job, about 30 min of hands-on time:**

1. Install 2 packages: `pip install gepa==0.1.4 "openai>=3.66"` (2 min)
2. Check that GPU nodes reach the internet: `python scripts/launch_mas_pipeline.py --gpu-check` (5 min, mostly queue)
3. Save the OpenAI key Demian sends you in `~/.openai_key` (2 min, step 3 below)
4. Copy the PrimeVul and TOSSS `data.jsonl` files into `data/secsafety/` (5 min, step 4 below)
5. Launch 3 jobs: `python scripts/launch_gepa.py --config configs/gepa/<healthcare|primevul|tosss>.yaml` (2 min)

**Then wait:** about 1-3 GPU-hours per job. If a job dies, run `python scripts/launch_gepa.py --resume <run folder>`; finished
work is reused.

**Send back:** `summary.md`, `test_*/metrics.md` and `dynamics.md` from each run folder (list in step 6). Never commit
`evals/` or `records_shard*`: they contain benchmark text and the repo is public.

**Optional, 10 min:** the reproducibility check at the end of this doc (same prompt twice should give the same answers).

**Stuck?** See the Troubleshooting table at the end, then ping Demian.

Everything below is the detail behind these steps.

## What it does

The main part is tuning the task (system) prompt on **one agent answering alone**. The panel comes after, to see how much of
the gain carries over and what the debate adds. One GPU job per dataset:

1. **Stage `system` (the main one)**: GEPA rewrites the system prompt. Each rewrite is scored on a single Qwen3.8-27B agent,
   no debate: 4 independent answers per item, score = share right (e.g. 3 of 4 = 0.75).
2. **Stage `revise`**: GEPA rewrites the debate message (the text showing an agent its earlier answer and the other agents'
   answers), with the stage-1 system prompt fixed. Score = share of the 5 agents right after 2 debate rounds.
3. **Test** on the same 100-item test sample as the 2026-12-08/09 runs:

| Arm | Agents | System prompt | Debate message | Question it answers |
|---|---|---|---|---|
| `single_bare` | 1 (4 answers per item, averaged) | bare | -- | baseline |
| `single_tuned` | 1 (4 answers per item, averaged) | tuned | -- | did stage 1 help the single agent? |
| `mas_prev_bare` | 5, 5 rounds | bare | previous (the 2026-12-08/09 runs) | panel baseline |
| `mas_prev_tuned` | 5, 5 rounds | tuned | previous | does the single-agent gain carry over to the panel? |
| `mas_tuned` | 5, 5 rounds | tuned | tuned | what does tuning the debate add on top? |

   Then `dynamics.md`: for the three panel arms, how often a lone dissenter gives in when it was right or wrong, and
   right-to-wrong vs wrong-to-right flips.

Details that matter:
- **Start from bare prompts**, not the evaluated ones: task and label names only (`seed:` in `configs/gepa/*.yaml`).
- **Tuning items never touch the test sample** or its pairs (PrimeVul, TOSSS): 100 training items (GEPA draws 24 per proposal)
  and 100 validation items, stratified by gold.
- **Training on contested items only**: before stage 1, the bare prompt answers a pool of 600 items 4 times each. Training
  keeps only items it sometimes gets right and sometimes wrong: there a better prompt can show. Items it always gets right or
  always wrong barely move with the prompt and only add noise. **Validation is not filtered**, so a rewrite that breaks easy
  items still loses at selection. In the dry run on `gpt-6-luna`, 20% of the items were contested.
- **Why share scores**: with one answer scored right/wrong, re-running the same prompt on 20 items gave anything from 7 to 10
  right, as large as the prompt effects we look for. Averaging 4 answers cuts that noise roughly in half.
- **5 proposals per stage**, 10 per dataset. GEPA has no generations: each iteration rewrites one parent prompt, tests the
  rewrite on 24 training items against the parent, and scores it on validation only if it did better. The parent is drawn
  from the candidates that are best on at least one validation item, weighted by how many.
- **The mutation model sees its earlier attempts**: each mutation prompt lists the stage's earlier rewrites and how they did
  ("no better than its parent, 0.45 vs 0.50, dropped"), with "do not repeat them; try a different idea". Without it, the
  rewrites in the first dry run all converged on the same "read carefully, compare the options" advice.
- **Seeds**: the bare system prompt and a neutral debate message ("Here is the task again, with your earlier answer and the
  answers of other agents. ... Give your final answer."), without the previous prompt's double "Reconsider".
- **Naturalness gate**: before a rewrite is tested, a judge model scores it 1-5 on whether it reads like general instructions a
  person would write for the task. Below 4, or longer than 3x the starting prompt's words (at least 120 words, so one-sentence
  seeds can grow), it is rejected without any GPU work. The mutation prompt states the same word limit.
- **Mutation prompt** replaces GEPA's default, which tells the model to copy "niche and domain specific facts" from the
  examples into the prompt (overfitting). Ours asks for general fixes and forbids item-specific content.
- **OpenAI API** for the mutation and judge models: `gpt-6-luna`, reasoning effort xhigh (the top level it accepts; `max` is
  rejected) for mutation and low for the judge (`lms:` in the configs). About 20 calls per dataset.
- **Same random draws for every candidate**: Qwen's sampling seed depends only on (item, round, agent), so score differences
  between prompts are not sampling noise from different draws.

## Status

| Part | Files | Tested |
|---|---|---|
| GEPA adapter, tuning split, gate, mutation and judge prompts | `steering_agents/panel/gepa_opt.py` | CPU tests |
| Driver (both stages, resume, summary, the five test configs) | `scripts/gepa_panel.py` | CPU tests; dry run on the OpenAI API |
| Slurm launcher (both stages, the five test arms, dynamics; one job) | `scripts/launch_gepa.py` | `--dry-run` sbatch checked |
| OpenAI engine (dry run, cross-model check) | `steering_agents/llm_openai.py`, `scripts/run_panel.py --engine openai` | dry run |
| Debate message as one template (`prompts.revise_template`) | `steering_agents/panel/app.py`, `spec.py` | CPU tests; old configs unchanged |
| Configs | `configs/gepa/{healthcare,primevul,tosss,healthcare_micro}.yaml`, `configs/panel/*_r5.yaml`, `configs/benchmarks/{primevul,tosss}.yaml` | |
| Debate dynamics table | `scripts/panel_dynamics.py` | on the committed runs (reproduces section 2 of the proposal) |
| Tests | `tests/gepa_panel_test.py` | passes |

Dry run result: see "Dry run" at the end.

## Your steps on the cluster

About 30 minutes of setup, then three jobs of about 1-3 GPU-hours each.

### 1. Code and packages

```
git pull && git checkout gepa-prompt-tuning
conda activate resman_fla
pip install gepa==0.1.4 "openai>=3.66"          # also in env/requirements.txt
python tests/gepa_panel_test.py                  # CPU, about 10 s: "all GEPA tests passed"
```

### 2. Internet from the GPU nodes

The job calls the OpenAI API from the GPU node. Check once:

```
python scripts/launch_mas_pipeline.py --gpu-check   # the log ends with "internet: yes" or "internet: no"
```

If it says no, the job cannot run as is. Tell Demian; the fallback is to run the driver on the login node against a `vllm serve`
job, which is not implemented.

### 3. OpenAI key

Demian sends you a project key with a spending limit. Store it outside the repo, readable only by you:

```
umask 077; printf '%s' 'sk-...' > ~/.openai_key
OPENAI_API_KEY=$(cat ~/.openai_key) python scripts/gepa_panel.py --config configs/gepa/healthcare.yaml --check-lms
```

`--check-lms` makes one tiny call per model and prints the replies. The job reads the key from the file at run time; it is never
written into the sbatch file or the repo.

### 4. Data for PrimeVul and TOSSS

They are not in git (`data/` is ignored; the repo is public). Copy your built files into this checkout:

```
mkdir -p data/secsafety/primevul data/secsafety/tosss
cp <your>/data/secsafety/primevul/data.jsonl data/secsafety/primevul/
cp <your>/data/secsafety/tosss/data.jsonl data/secsafety/tosss/
python scripts/gepa_panel.py --config configs/gepa/primevul.yaml --split-only
python scripts/gepa_panel.py --config configs/gepa/tosss.yaml --split-only
```

`--split-only` prints the tuning split. The benchmark specs (`configs/benchmarks/primevul.yaml`, `tosss.yaml`) are copied from
your 2026-12-09 `panel_config.json` files; they expect `input.code` (PrimeVul), `input.option_a` / `input.option_b` (TOSSS) and
`meta.group` for the pairs.

**PrimeVul**: the test sample is the 100 items of `meta.subset: pairs50`, so `configs/gepa/primevul.yaml` draws tuning items
from all other PrimeVul rows (`tuning.filter: {}`), excluding every test pair. If your data has another paired subset, set
`tuning.filter: {meta.subset: <that subset>}` so the tuning task matches the test (paired functions).

### 5. Launch

```
python scripts/launch_gepa.py --config configs/gepa/healthcare.yaml --dry-run    # look at the sbatch
python scripts/launch_gepa.py --config configs/gepa/healthcare.yaml
python scripts/launch_gepa.py --config configs/gepa/primevul.yaml
python scripts/launch_gepa.py --config configs/gepa/tosss.yaml
```

Each prints its run folder. Default time box: 8 hours (`--hours`). Expected per dataset: about 2,400 Qwen calls for the
contested screen, 2,200 for stage `system`, 8,000 for stage `revise`, 9,800 for the test arms; about 1.5-4 GPU-hours (the
earlier runs did 3,200 calls in 6-33 minutes on one H200). If a job stops, resubmit with
`python scripts/launch_gepa.py --resume <run folder>`: finished model calls, gate decisions and stages are reused.

Progress is in `<run>/logs/gepa_*.out`: one line per evaluated prompt, e.g.
`[system] ede3680e19aa: score 9/20, judge 5.0` or `REJECTED (naturalness judge gave 3.0: ...)`.

### 6. What to send back

From each run folder (none of these contain benchmark text):

- `gepa/summary.md`: starting vs tuned prompts, validation scores, judge scores, token usage
- `gepa/mas_tuned_config.yaml`, `gepa/work_*/candidates.jsonl` (every proposal, gate result, score)
- `test_*/metrics.md` (five arms), `dynamics.md`

Do not commit `gepa/work_*/evals/` or `test_*/records_shard*.jsonl`: they contain the prompts with the item text.

### 7. Cross-model check (optional, no GPU)

Run both prompts on a second model through the API, 50 test items each, from the login node:

```
export OPENAI_API_KEY=$(cat ~/.openai_key)
for ARM in single_bare single_tuned; do
  python scripts/run_panel.py --config <run>/gepa/${ARM}_config.yaml --out-dir <run>/xmodel_${ARM} --engine openai \
      --openai-model gpt-6-luna --openai-effort low --n-items 50
done
```

If the tuned prompt gains on Qwen but loses on the second model, it is fitted to Qwen.

## Knobs

All in `configs/gepa/<dataset>.yaml`:

| Key | Default | Meaning |
|---|---|---|
| `seed.system`, `seed.revise` | bare prompts | starting texts; `revise` must contain `{own}` and `{peers}` once each |
| `tuning.contested`, `tuning.pool` | true, 600 | train on contested items found in a screened pool of this size (smaller if the data has fewer) |
| `score` | `share` | per-item score: share of correct answers; `vote` = 0/1 on the panel's vote |
| `test_samples` | 4 | answers per item in the single-agent test arms |
| `tuning.train`, `tuning.val`, `tuning.seed`, `tuning.filter` | 100, 100, 1, test filter (PrimeVul: `{}`) | tuning items, all outside the test sample |
| `minibatch` | 24 | items per proposal test |
| `stages[].agents`, `stages[].rounds` | system: 4, 0; revise: 5, 2 | answers per item (system: independent, no debate) or panel size, and debate rounds |
| `stages[].iterations` | 5 | proposals per stage |
| remove the `revise` line in `stages` | | system prompt only; the test then has four arms |
| `gate.min_score`, `gate.max_len_ratio` | 4, 3.0 | naturalness threshold; length cap = ratio x max(seed words, 40) words |
| `lms.reflection`, `lms.judge` | `gpt-6-luna`, effort xhigh / low | OpenAI models for mutation and judging |

## Costs

- **GPU**: about 22,000 Qwen calls per dataset (screen 2,400, stage `system` 2,200, stage `revise` 8,000, test arms 9,800).
- **OpenAI**: mutation and judge, about 20 calls per dataset; a few cents on `gpt-6-luna` (Standard tier: $0.10 / $0.50
  per 1M input / output tokens, pricing page read 2026-12-11).

## Troubleshooting

| Symptom | Cause, fix |
|---|---|
| `missing OpenAI key file` in the log | step 3 |
| `openai.APIConnectionError` | the GPU node has no internet (step 2) |
| `tuning pool has N items ... need M` | lower `tuning.train` / `tuning.val`, or set `tuning.filter` (step 4) |
| `only N contested items in a pool of M` | raise `tuning.pool`, or set `tuning.contested: false` |
| Every proposal `REJECTED (naturalness judge ...)` | the reasons are in `candidates.jsonl`; lower `gate.min_score` only if the judge is clearly wrong |
| A stage ends with "best" equal to the seed | no proposal beat the starting prompt on validation; a valid result (ties go to the seed) |
| `reasoning_effort` rejected by the API | change `lms.*.reasoning_effort` to a value the model accepts |

## Dry run 1 (2026-12-11, `gpt-6-luna` in every role, no GPU; before share scores, contested items and the attempt history)

`configs/gepa/healthcare_micro.yaml` on MedXpertQA: 30 training / 20 validation items, 10-item minibatches, 5 proposals per
stage. The task model here is `gpt-6-luna` (effort low), not Qwen, so the numbers show that the loop works, not what Qwen will
do. 20 items is noise-level: one item is 5 pp.

### Stage `system` (one agent): how the prompt evolved

| # | Parent | Rewrite (start) | Words | Judge | Minibatch (rewrite vs parent) | Outcome |
|---|---|---|---|---|---|---|
| seed | | "You are a physician taking a medical licensing exam. Choose the single best answer." | 14 | 5 | | validation 7/20 |
| 1 | seed | "Act as a careful medical licensing examinee. Identify exactly what the question asks..." | 79 | 5 | 5/10 vs 5/10 | dropped (tie) |
| 2 | seed | "Solve as a careful clinician taking a medical licensing exam..." | 94 | 5 | 6/10 vs 5/10 | **validation 9/20, kept, new best** |
| 3 | #2 | "Approach each item as a precise clinical decision. First identify whether it asks for a diagnosis, mechanism..." | 119 | 5 | 4/10 vs 6/10 | dropped |
| 4 | seed | "Act as a careful medical licensing-exam candidate. Identify exactly what the question asks..." | 78 | 5 | 6/10 vs 6/10 | dropped (tie) |
| 5 | seed | "You are a physician taking a medical licensing exam. Identify exactly what the question asks..." | 82 | 5 | 4/10 vs 4/10 | dropped (tie) |

The tuned prompt (#2), general advice with no item-specific content:

> Solve as a careful clinician taking a medical licensing exam. Identify exactly what the question asks and which details
> distinguish the options; infer only what the stem supports. Apply established medical evidence and current standard-of-care
> guidance, including the relevant evidence hierarchy when asked. Compare all choices against the full clinical context,
> including contraindications, timing, and specific criteria. Choose the best-supported option, not merely one that could be
> reasonable. Avoid anchoring on the first familiar association, and reconsider your choice if another option fits the question
> better; do not change it without a clear reason.

### Stage `revise` (5-agent panel, 2 debate rounds)

Seed debate message: validation 8/20. All 5 rewrites tied the seed on their minibatch (4/10, 6/10, 6/10, 6/10, 5/10), so none
reached validation and the tuned debate message is the seed. Judge scores: seed 4, rewrites 5. A typical rewrite: "Re-read the
task and solve it independently before weighing the proposed answers. ... do not treat consensus as proof or keep your answer
from inertia. Change your answer only when a stronger, task-specific reason supports doing so."

### Test (20 held-out items)

| Arm | Accuracy |
|---|---|
| `single_bare` | 7/20 (35%) |
| `single_tuned` | 11/20 (55%) |
| `mas_prev_bare` (previous debate prompt, 5 rounds) | round 0 vote 9/20, after 5 rounds 10/20 |
| `mas_prev_tuned`, `mas_tuned` | not run in the dry run (stopped to save time) |

Dynamics of `mas_prev_bare`: lone dissenters gave in 4/4 times when right and 14/14 when wrong; agents switched to a wrong
answer 64 times and to a right one 44 times. The same pattern as Qwen in the earlier runs, now on a different model.

### Cost

About 3,000 `gpt-6-luna` calls in total, including an earlier aborted run (about 1.8M input, 0.8M output tokens), roughly $0.60 at Standard prices. Wall time: stage
`system` 2 min, stage `revise` 5 min, a 20-item panel arm 80 s.

## Dry run 2 (2026-12-11, `gpt-6-luna`, with share scores, contested items and the attempt history)

Same micro config, 20 validation and 20 test items.

- **Contested screen**: 150 pool items x 4 answers: 31 contested, 57 always right, 62 always wrong. Training used 30.
- **Stage `system`**: 0 of 5 rewrites beat the seed on their minibatch (share right: 0.47 vs 0.53, 0.47 vs 0.47, 0.60 vs
  0.62, 0.47 vs 0.57, 0.33 vs 0.45). The tuned prompt is the seed.
- **Stage `revise`**: 0 of 5 again (0.48 vs 0.58, 0.44 vs 0.54, 0.64 vs 0.84, 0.48 vs 0.60, 0.62 vs 0.62). The tuned debate
  message is the seed.
- **The attempt history worked**: the five system rewrites tried different strategies (match the answer to the level asked,
  treat options as competing claims, name the tested principle, test the leading choice against its closest rival) instead of
  the near-identical "read carefully" texts of dry run 1. All judge scores 5.

**The main finding is the noise.** `single_bare` and `single_tuned` had *identical* configs (the tuned prompt was the seed),
yet scored 0.475 vs 0.400 mean accuracy (80 answers each) and 9 vs 5 of 20 by plurality vote. Same for the panel: the
previous-debate-prompt arm repeated with the same prompts scored 0.44 at round 0 in dry run 1 and 0.48 here. Two reasons:

1. The OpenAI API treats `seed` as best effort, so the "same draws for every candidate" design does not hold there. vLLM with a
   per-request seed should reproduce draws; check it on the cluster (below).
2. 20 items x 4 answers is far too few. So the dry-run accuracies show the loop works, not whether a prompt helps; the
   7/20 -> 11/20 of dry run 1 was most likely noise too.

**Fixed after this run**: the contested screen now uses separate draws. Before, GEPA reused the screen's draws when scoring the
seed on training items, the same lucky or unlucky draws that made each item contested. There are more mostly-wrong items than
mostly-right ones, so that likely flattered the seed and may explain why most rewrites scored below it here.

**Panel conformity on `gpt-6-luna`**: lone dissenters gave in 10/10 times when right and 10/10 when wrong (dry run 1: 4/4 and
14/14); agents switched to a wrong answer 70 times and to a right one 30 times. The previous debate prompt makes a different
model conform just like Qwen did.

Cost: about 2,000 `gpt-6-luna` calls, about $0.50.

### Reproducibility check on the cluster (10 min, before the real runs)

On a GPU node (an interactive `salloc` session), run the same small config twice into two folders and compare the answers;
with vLLM's per-request seeds they should match:

```
python scripts/run_panel.py --config configs/panel/healthcare_r5.yaml --out-dir /tmp/repro_a --n-items 10 --rounds 1
python scripts/run_panel.py --config configs/panel/healthcare_r5.yaml --out-dir /tmp/repro_b --n-items 10 --rounds 1
diff <(cut -c1-400 /tmp/repro_a/decisions.jsonl) <(cut -c1-400 /tmp/repro_b/decisions.jsonl) && echo identical
```

If they differ, the comparisons still work (they are averaged over 4 answers x 24-100 items), but treat validation gains under
about 5 pp as ties.
