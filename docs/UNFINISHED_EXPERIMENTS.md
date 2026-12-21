# Unfinished experiments (status 2026-12-20)

Healthcare (MedXpertQA) panel experiments: what is done, what is still to run, and how to run it on any cluster.
Every run uses the same 100 test questions (`sample: {n_items: 100, seed: 0}`).

## Done (results in git, `results/deltaai/runs/`)

Load any run with `steering_agents.panel.analysis.load_run("results/deltaai/runs/<run>/panel")`. The records are gzipped
and the loaders read them directly.

Panel accuracy (plurality) at round 0 and at round 5, or the final round where marked.

| Run folder | Setup | Round 0 → round 5 |
|---|---|---|
| `healthcare_r10_int_20261208_150328` | Qwen3.8, 5 agents, anonymous shuffled peers, 10 rounds, MTP 2 | 0.34 → 0.42 (round 10: 0.42) |
| `healthcare_r5_test_20261208_123106` | same, 5 rounds (no MTP) | 0.36 → 0.44 |
| `healthcare_r5_4agents_20261218_082741` | same, 4 agents, 5 rounds | 0.36 → 0.45 |
| `healthcare_r10_shared_thinking_20261218_005530` | as the first row, but peers' and own private reasoning shared (`peers.think`) | 0.33 → 0.38 (round 10: 0.38) |
| `healthcare_vanilla_debate_20261218_005947` | paper's Vanilla Debate: 4 agents, "verify" prompt, Peer 1–3 in fixed order, vote-then-judge | 0.33 → 0.39 |
| `healthcare_sc20_vote_20261218_005945` | paper's SC@20: 20 samples, plurality, no debate | 0.41 |
| `healthcare_r10_qwen4_low32k_20261217_150953` | Qwen4-35B-A3B (effort low, 32k tokens), anonymous peers, 10 rounds, MTP 3 | 0.44 → 0.48 (round 10: 0.49) |
| `healthcare_r10_qwen4_transcript_low32k_20261217_150953` | Qwen4, fixed names Agent 1–5 + full transcript + "You are Agent k" | 0.44 → 0.46 (round 10: 0.46) |
| `healthcare_qwen38_profile_20261218_005945` | thicket profile: 48 perturbed Qwen3.8 agents + base model on 200 construction questions (no test overlap) | — |

## Still to run

### A. The paper replication: four thicket debates (Qwen3.8; docs/thicket.md)

They use the profile already in git, so no new profiling is needed. Each is one GPU job of about 30–60 minutes and needs
about 110 GB of host memory: the weight snapshot is 50 GiB, and profiling peaked at 86 GiB.

```bash
P=results/deltaai/runs/healthcare_qwen38_profile_20261218_005945/profile
for c in top_accuracy_debate ac_greedy_debate sc_greedy_debate thicket_vote20; do
  python scripts/launch_panel.py --config configs/panel/thicket/healthcare_$c.yaml --hours 2 --thicket-profile $P --mem 110G
done
```

Without Slurm (one GPU, sequentially):

```bash
python scripts/run_panel.py --config configs/panel/thicket/healthcare_ac_greedy_debate.yaml --out-dir runs/ac_greedy/panel \
  --thicket-profile $P --max-model-len 262144 --max-num-seqs 300
```

| Config | Paper name | Agents |
|---|---|---|
| `healthcare_top_accuracy_debate.yaml` | Top-4 Debate | the 4 most accurate thicket agents |
| `healthcare_ac_greedy_debate.yaml` | AC-Greedy Debate (their method) | answer-coverage society (labels) |
| `healthcare_sc_greedy_debate.yaml` | SC-Greedy Debate (their method, label-free) | support-coverage society |
| `healthcare_thicket_vote20.yaml` | Neural Thicket Vote | the 20 most accurate thicket agents, vote only |

All use the model card's sampling (temperature 1.0, top_p 0.95, top_k 20), not the paper's greedy decoding. Each run picks
its society from the profile at start, deterministically, and saves it as `society.json`. Two runs from different
clusters therefore use the same agents.

**When done**, compare all six methods on the same 100 questions:
- round-3 vote (paper Table 1) and round-5 vote-then-judge;
- the headroom decomposition (proposal hit, initial vote, recovered, new correct, damaged), as in `docs/thicket.md`.

**Check first:** the log line `thicket: weight snapshot taken` and `vllm_kv_blocks` in `panel/engine.json`. The first
debate also tests the switching code on that cluster's GPU and vLLM version.

### B. Optional (not decided)

1. **Repeats with new seeds**, to measure run-to-run variation: one run per setup on 100 questions leaves intervals of
   ±6–7 points. Keep the same questions and change only the request seeds. That needs a small code change: seeds are
   derived from the call keys (`seed_for` in `steering_agents/llm.py`), so a config option such as a seed offset has to
   be added first.
2. **Qwen4 with the official settings:** `reasoning_effort: high` and `max_tokens: 65536`, 5 rounds (conda env `qwen4`,
   vLLM ≥ 0.36 nightly; see `configs/panel/healthcare_r10_qwen4.yaml` and the memory notes in it).
3. **More test questions** (`n_items: 300`), the cheapest way to tighten the intervals for every comparison above.

## Setting up another cluster

1. **Cluster profile:** copy `configs/clusters/deltaai.yaml` to `configs/clusters/<name>.yaml` and edit the paths (HF cache,
   experiments), conda env, Slurm account/partitions and `vllm.max_model_len` / `max_num_seqs`. Select it with
   `--cluster <name>` or the `STEERING_CLUSTER` environment variable.
2. **Environment:** the `steering_agents` conda env (vLLM 0.25.1) for Qwen3.8; `env/` has the setup scripts.
3. **Model:** download `Qwen/Qwen3.8-27B` into the HF cache on a node with internet. Jobs run with `HF_HUB_OFFLINE=1`.
4. **Data:** MedXpertQA is in git (`data/demian/healthcare/data.jsonl`). The RiskGov (mental_health) data must be built
   locally and never committed.
5. **CPU check:** `python tests/panel_test.py` must pass, then a fake run:
   `python scripts/run_panel.py --config configs/panel/thicket/healthcare_ac_greedy_debate.yaml --out-dir /tmp/x --engine fake --thicket-profile $P`
6. **GPU memory:** Qwen3.8-27B bf16 needs about 54 GB plus cache. 80 GB GPUs work, with less room for parallel requests.
   With `--mtp N`, keep `--max-num-seqs` at 532 or below on 96 GB GPUs, or vLLM refuses to start MTP (it falls back
   without it).

**To avoid running the same job twice:** the four thicket debates are also queued on DeltaAI as jobs 3808923–3808926.
Cancel whichever copy you don't need.
