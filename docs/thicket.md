# Neural-thicket debate: replicating "When Debate Helps" in the panel framework

Zhao et al. 2026, *When Debate Helps: Proposal Supply and Verification-Aware Readout in Multi-Agent Reasoning*
(arXiv 2610.04686, code: github.com/Wang-ML-Lab/when-debate-helps).

**The paper's idea.** Debate can only beat a majority vote when some agent proposed the right answer and the vote missed it
("recoverable headroom"). Copies of one model that differ only by sampling seed rarely disagree in useful ways. The paper
makes agents differ by **perturbing the model's weights**, θ_m = θ_0 + σ·ε(seed_m) (a "neural thicket"). It profiles many
such agents on a construction split, and picks K whose correct answers **cover different questions** (AC-Greedy: with labels;
SC-Greedy: label-free). These K agents then debate with a "verify" prompt, and the final answer is a majority vote, with a
judge (the unperturbed model) on ties.

This page describes how that maps onto our panel framework, how to run it, and where it differs from the paper.

## Pipeline

```
1. profile    scripts/launch_thicket_profile.py   N perturbed candidates answer the construction questions (one row each)
2. select     scripts/thicket_select.py           pool summary; Top-K / AC-Greedy / SC-Greedy / random society of K
3. debate     scripts/launch_panel.py             a panel whose agent a_k runs on society member k's weights
```

Step 2 also happens automatically at the start of every thicket debate run, deterministically from the profile, and the
chosen society is saved as `society.json` in the run folder. The standalone script is for looking at the pool.

```bash
# 1. profiling: 49 candidates (48 perturbed + the base model) x 200 construction questions, in 4 parallel jobs
python scripts/launch_thicket_profile.py --config configs/thicket/healthcare_qwen38_profile.yaml --shards 4 --hours 2 --dry-run
python scripts/launch_thicket_profile.py --config configs/thicket/healthcare_qwen38_profile.yaml --shards 4 --hours 2
python scripts/launch_thicket_profile.py --resume <run> --hours 2          # if a shard ran out of time (finished candidates are kept)

# 2. look at the pool
python scripts/thicket_select.py --profile <run>/profile --summary --k 4

# 3. the paper's comparison, on the same 100 test questions as our other healthcare runs
P=<run>/profile
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_vanilla_debate.yaml   --hours 2
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_top_accuracy_debate.yaml --hours 2 --thicket-profile $P --mem 200G
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_ac_greedy_debate.yaml  --hours 2 --thicket-profile $P --mem 200G
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_sc_greedy_debate.yaml  --hours 2 --thicket-profile $P --mem 200G
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_sc20_vote.yaml        --hours 1
python scripts/launch_panel.py --config configs/panel/thicket/healthcare_thicket_vote20.yaml   --hours 2 --thicket-profile $P --mem 200G
```

Thicket jobs need about 200 GB of host memory (`--mem 200G`): the original weights are kept in CPU RAM to restore them
exactly (about 55 GB for Qwen3.8-27B).

## Methods and baselines (paper Table 1)

| Config (`configs/panel/thicket/`) | Paper name | Agents | Rounds | Readout |
|---|---|---|---|---|
| `healthcare_sc20_vote.yaml` | SC@20 | 20 samples of the base model | 0 | plurality |
| `healthcare_thicket_vote20.yaml` | Neural Thicket Vote | top-20 thicket agents by construction accuracy, greedy | 0 | plurality |
| `healthcare_vanilla_debate.yaml` | Vanilla Debate | 4 copies of the base model (sampling seeds differ) | 5 | vote-then-judge |
| `healthcare_top_accuracy_debate.yaml` | Top-4 Debate | 4 most accurate thicket agents, greedy | 5 | vote-then-judge |
| `healthcare_ac_greedy_debate.yaml` | **AC-Greedy Debate** | answer-coverage society, greedy | 5 | vote-then-judge |
| `healthcare_sc_greedy_debate.yaml` | **SC-Greedy Debate** | support-coverage society (label-free), greedy | 5 | vote-then-judge |

The debate configs share the paper's protocol:
- Round 0: independent answers.
- Rounds 1–5: each agent sees the question, its own previous answer, and the other agents' previous answers as "Peer 1–3",
  in fixed order (not shuffled).
- Each revision ends with the paper's "verify" instruction: write a short verification note on the single most important
  agreement or disagreement, then give the final answer. The note goes in our `rationale` field.
- Readout `vote_then_judge`: plurality vote. On a tie, the base model, decoding greedily, reads the tied candidates with the
  paper's tie-break prompt and decides. It runs after the last round on every item, but its answer is used only on ties.
- `metrics.md` reports both vote and vote-then-judge per round. The paper's Table 1 uses the round-3 vote; its other tables
  use round-5 vote-then-judge.

The paper's decomposition is already in our metrics (`dynamics` in `metrics.json`):

| Paper | Our metric |
|---|---|
| proposal hit | `proposal_coverage` |
| recoverable headroom H | `headroom.n` |
| recovery | `headroom.recovered` |
| damage L | `damage` |
| new correctness I | `repair_from_all_wrong` |

## Implementation

| Piece | File |
|---|---|
| Weight perturbation (seeded Gaussian, absolute or RMS-relative σ, include/exclude regex, exact restore from a CPU copy) | `steering_agents/thicket.py` (`Perturber`) |
| Running it inside vLLM | `ThicketWorkerExtension`, passed as vLLM's `worker_extension_cls` and called with `collective_rpc`. One model load serves every agent. |
| Switching agents | `Engine.set_agent(spec)`: restore, apply the new noise, **reset the prefix cache** (cached keys, values and Mamba states belong to the old weights) |
| Batching | `Runner` groups each phase's calls by agent (a thicket app sets `agent_model`): agent 1's calls for all items, then agent 2's, ..., base-model calls (judge) last. Each record stores `agent_model`. |
| Per-role sampling | `PanelApp.sampling`: thicket agents greedy (`temperature 0`), judge as `orchestrator.sampling`, base agents as `agents.sampling` (default: model card) |
| Profiling | `scripts/thicket_profile.py`: seed bank as in the paper's `seeds.py`; construction split = benchmark minus the 100 test items (checked: no overlap); one row per candidate, resumable, sharded |
| Selection | `steering_agents/panel/thicket_select.py`: port of the paper's `selection.py`. It picks the same agents as their code (checked on a synthetic pool: Top-K, AC-Greedy and SC-Greedy, K = 4 and 20). |
| Readout | aggregator `vote_then_judge` (`steering_agents/panel/aggregate.py`) |

CPU tests (`tests/panel_test.py`):
- exact restore, same seed gives the same noise, different seeds differ, noise std ≈ σ, filters;
- one weight switch per agent per phase, in agent order, judge on the base model;
- greedy sampling reaches the engine;
- vote-then-judge uses the judge only on ties.

The fake-engine pipeline (profile → select → every config) runs with `--engine fake`. **Not yet tested on a GPU:** the vLLM
worker extension and the cost of a weight switch. The first profiling job will show both: its log prints the snapshot size
and, per candidate, accuracy, invalid answers and seconds.

## Where this differs from the paper

1. **Thinking models.** The paper used non-thinking Instruct models (Qwen3-4B-Instruct, OLMo-3-7B-Instruct) whose whole
   chain of thought is the response. Ours think privately, and peers see only the final label and rationale. The paper clips
   peer responses to 800 characters, which can cut off the final answer of a long solution; we always show the answer.
2. **Greedy decoding with thinking.** As in the paper, thicket agents decode at temperature 0, so an agent is a fixed function
   of its weights. Qwen's model card advises against greedy decoding in thinking mode, because of repetition loops. Check the
   `invalid` count per candidate in the profile log. If it's high, set `decoding: sampled` (model-card sampling with a fixed
   seed per agent) in the profile config and the debate configs. Then agents differ by weights and by sampling.
3. **Base-model sampling.** Vanilla Debate and SC@20 use the model card's sampling (temperature 1.0, top_p 0.95, top_k 20).
   The paper used temperature 0.7 / top_p 0.95; set `agents.sampling: {temperature: 0.7, top_p: 0.95}` to match.
4. **Pool size.** We profile 48 candidates on 200 questions (the paper: 300–500). Each candidate costs a full pass of the
   27B model over the construction split. Raise `counts_per_sigma` and the shard count for a bigger pool.
5. **Same seeds, different agents.** vLLM fuses some weight matrices and we draw noise in chunks, so seed s is not the
   paper's agent s. It is an agent from the same distribution.
6. **The judge runs on every item** after the last round, not only on ties: about 100 extra calls. Only the tie answers are
   used, so the readout is the same.

## Cost (Qwen3.8-27B on one GH200, from our earlier healthcare runs: ~1,300 tokens per call, ~1,500 tokens/s)

| Step | Calls | Estimate |
|---|---|---|
| Profiling, 49 candidates × 200 questions | 9,800 | ~13M tokens ≈ 2.5 GPU-hours → 4 shards of ~45 min + startup, plus a few seconds per weight switch |
| One thicket debate (4 agents, 5 rounds, + judge) | 2,500 | ~45–60 min. Batches are per agent (100 calls), so throughput is lower than our 500-call rounds. |
| Thicket vote20 | 2,000 | ~30–45 min (20 weight switches) |
| SC@20 / Vanilla Debate | 2,000 / 2,500 | ~30 / ~40 min |

For Qwen4-35B-A3B, use the `qwen4` env (`--conda-env qwen4`) and its engine settings (`configs/panel/healthcare_r10_qwen4.yaml`).
Its 20B n-gram embedding table lives in host memory. Exclude it from the perturbation (`exclude: "visual|ngram"`, after
checking the parameter names in the first log); perturbing it on the CPU would be very slow.
