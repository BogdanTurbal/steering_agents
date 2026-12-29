# Handover: Round 1+ Communication Protocol Plugin System & 10 Healthcare Panel Protocols

**Branch:** `feat/communication-protocols` (branched from `main` at `e0ab503`)  
**Full 10-protocol specification:** `docs/communication_protocols.md`  
**Ready-to-run cluster config:** `configs/panel/healthcare_10protocols_ranked_top2.yaml`

---

## 1. What Was Built

To test whether structured Round 1+ communication can convert the **Ranked Top-2 Round 0 ceiling** (from `healthcare_panel_results_v4.pdf`) into higher final accuracy without conformity damage, this branch adds:

1. **A decoupled two-slot panel architecture** separating **Round 0 initialization** (benchmark, agents, personas/thicket, 1-answer vs. Ranked Top-2) from **Round 1+ communication protocols** (pluggable subclasses of `Protocol`).
2. **10 complete, distinct Round 1+ communication protocols** registered alongside the existing `debate` and `independent` baselines (12 total protocols in `steering_agents/panel/protocols/`).
3. **Reusable Round 0 seeding (`--seed-r0`)** in both `scripts/run_panel.py` and `scripts/launch_panel.py` so new Round 1+ protocols can be evaluated on cached Round 0 outputs at zero Round 0 GPU cost.
4. **Full metrics, resume, sharding, and analysis support** for variable round counts, sparse-voting protocols, zero-vote protocols, deterministic native decisions (`dec:<id>`), and conditional tie-break judges (`on_tie` / `never` / `always`).

---

## 2. How the Architecture & Data Flow Work

### Two Independent Slots + Per-Call `model_slot`
- **Slot 1 — Round 0 (`t = 1`, `phase = "initial"`):** Owned by `PanelApp` and the YAML config (`agents`, `benchmark`, `multi_initial`). Runs **once** per item and is shared across every protocol listed in `protocols:`. Protocols never mutate Round 0 prompts, sampling, or inputs.
- **Boundary normalization (`normalize_r0()` in `steering_agents/panel/protocols/base.py`):** Converts any Round 0 format (1-answer, Ranked Top-2, variable-k, failed) into a uniform `R0Record` per agent (`candidates`, `label`, `rationale`, `failed`, `think`), stripping `oracle`, `gold`, item `meta`, and unauthorized `_think`.
- **Slot 2 — Round 1+ (`t = 2..1 + max(n_rounds)`):** Each protocol is registered via `@register("<name>")` in `steering_agents/panel/protocols/` and invoked per item with an isolated deep-copied `RoundCtx`:
  ```
  run.state["initial"] ──► normalize_r0() ──► proto.init_state(run_id, r0, cfg)
                                                      │
  For each round r = 1..n_rounds and subphase s in proto.subphases(r, cfg):
    1. proto.calls(ctx, r, s)          ──► list[Call] (optional call.info["model_slot"] / ["sampling"])
    2. Runner batches & retries        ──► appends every reply immediately to records_shard*.jsonl
    3. proto.parse(call, text, ctx)    ──► parsed dict (or None -> retry, else {"failed": True})
    4. proto.apply(state, r, s, res)   ──► pure deterministic update to run.state["proto_state"][pid]
                                                      │
  At final round (t == 1 + n_rounds):
    5. Optional orch:<pid> tie-break   ──► governed by proto.orchestrator_policy() (never / on_tie / always)
    6. Optional proto.decide(...)      ──► zero-LLM authoritative decision saved as synthetic `dec:<pid>`
  ```
- **Per-call `model_slot` routing (`PanelApp.agent_model` / `PanelApp.sampling`):** Protocols can set `info={"model_slot": "base"}` for unperturbed neutral roles (blind lab technicians, auditors, pairwise match judges, appeals reviewers) or `info={"model_slot": "a2"}` to run on a specific neural-thicket member's weights even when `call.agent` is a unique logical ID.

### Where Everything Lives
| Area | Files |
|---|---|
| Protocol plugin core | `steering_agents/panel/protocols/{__init__,base,registry,builtins,helpers}.py` |
| 10 new protocols | `steering_agents/panel/protocols/{courtroom,blind_lab,corridor_consults,dissent_hearing,mm_conference,ranked_ballot,evidence_board,independent_audit,pairwise_tournament,sealed_appeals}.py` |
| Panel harness & metrics | `steering_agents/mas.py`, `steering_agents/jsonio.py`, `steering_agents/panel/{app,spec,aggregate,metrics,analysis,fake}.py` |
| CLI & cluster scripts | `scripts/run_panel.py`, `scripts/launch_panel.py`, `scripts/panel_report.py`, `scripts/panel_dynamics.py` |
| Cluster config & docs | `configs/panel/healthcare_10protocols_ranked_top2.yaml`, `docs/communication_protocols.md` |
| Test suites | `tests/protocols_10_test.py`, `tests/protocol_plugin_test.py`, `tests/panel_test.py` |

---

## 3. The 10 Protocols at a Glance

All 10 protocols have **no persistent coordinator LLM** — scheduling, role assignment, shuffling, deduplication, and scoring are pure deterministic Python.

| # | Protocol ID | Rounds | Voting pattern | Core mechanism | Final decision | Tie-break judge (`orch`) |
|---|---|---|---|---|---|---|
| 1 | `courtroom` | 4 | Sparse (R4 vote) | Adversarial lawyer assignment (opening → cross-exam → closing + weakest point); fresh order-shuffled jurors | R4 vote (`protocol` = `vote_then_judge`) | `on_tie` (tied options only) |
| 2 | `blind_lab` | 3 | Sparse (R3 vote) | Agents order 1–2 standalone factual medical Qs → clerk dedups → 2 blind lab techs answer each Q with **zero vignette/options** | R3 private vote | `on_tie` (tied options only) |
| 3 | `corridor_consults` | 4 (`N=4`) | Sparse (R4 vote) | Circle 1-factorization: 3 isolated 1-on-1 consults restarting fresh from R0 each time; private notes only (zero global tally) | R4 private vote from own notes | `on_tie` (tied options only) |
| 4 | `dissent_hearing` | 5 | Sparse (R5 vote) | Alternative under review presents key claim → peers steelman + object → presenter corrects → peers rule `REFUTED\|CONCEDED` | R5 private vote | `on_tie` (tied options only) |
| 5 | `mm_conference` | 4 | Sparse (R4 vote) | Symmetric hospital M&M premortem assuming leader failed, then assuming main rival failed, then comparative grounding review | R4 private vote | `on_tie` (tied options only) |
| 6 | `ranked_ballot` | 5 | **Dense (R1–R5)** | Persistent ordered top-`k` differential every round; hidden Borda funnel narrows surviving slate without revealing counts | `decide()`: **IRV** (logs Borda & rank-1 plurality too) | Exact IRV/Borda tie only |
| 7 | `evidence_board` | 5 | Sparse (R5 vote) | Option-indexed Pro/Con whiteboard (cap 3/side, ≤1 new bullet/side/round, zero authorship/counts) + R4 challenge vetting (`STANDS`/`FALLS` → `[CONTESTED/WEAKENED]`) | R5 private vote from vetted board | `on_tie` (tied options only) |
| 8 | `independent_audit` | 2 | **Zero-vote** | Zero-debate control: per candidate, fresh blind Falsifier + Supporter audit cards; R2 head-to-head runoff only if top-2 tie | `decide()`: deterministic rubric score / R2 runoff | **Never** (`never`) |
| 9 | `pairwise_tournament` | 3 | Sparse (R3 finals) | Swapped-order 1-vs-1 fresh match judges (round-robin if `K≤4`, Swiss + semifinals if `K>4`) → Copeland standings → top-2 finals | `decide()`: finals majority / tie-break | 2–2 finals tie only |
| 10 | `sealed_appeals` | 5 | Sparse (R5 panel) | R1 matches `debate` R1 verbatim → seals provisional verdict `V_0` (stripping transcript/counts) → 4 targeted appeals → defense → select `R*` → R5 panel | `decide()`: overturn `V_0` **only** on ≥3/4 supermajority | **Never** (`never`) |

---

## 4. How to Run (Local Smoke Test → Cluster Pilot → Full Run)

### Step 0: Local CPU Sanity Check (~5 seconds)
```bash
uv run --offline --with pyyaml --with pandas --with torch python3 tests/protocols_10_test.py
uv run --offline --with pyyaml --with pandas --with torch python3 tests/protocol_plugin_test.py
uv run --offline --with pyyaml --with pandas --with torch python3 tests/panel_test.py
```

### Step 1: 10-Item Cluster Pilot (Recommended Before 100 Items)
Run 10 items first to measure actual `tok/s`, retry/failure rates per subphase, and `blind_lab` agreement rates:
```bash
python scripts/launch_panel.py \
  --config configs/panel/healthcare_10protocols_ranked_top2.yaml \
  --name healthcare_10proto_pilot10 \
  --n-items 10 --max-num-seqs auto \
  --gpus 1 --hours 2 --dry-run   # drop --dry-run to submit
```

### Step 2: 100-Item Full 11-Protocol Run (Fresh Round 0)
```bash
python scripts/launch_panel.py \
  --config configs/panel/healthcare_10protocols_ranked_top2.yaml \
  --name healthcare_10proto_100 \
  --max-num-seqs auto \
  --gpus 4 --hours 4
```

### Alternative: Reuse an Existing Ranked Top-2 Qwen3.8 Round 0 (`--seed-r0`)
If you already have a completed `healthcare_ranked_two_revealed_vanilla_debate` run directory (same model, effort, agents, and `multi_initial` instruction), pass its `panel/` directory to skip Round 0 generation:
```bash
python scripts/launch_panel.py \
  --config configs/panel/healthcare_10protocols_ranked_top2.yaml \
  --name healthcare_10proto_seeded100 \
  --seed-r0 /path/to/prev_ranked_top2_run/panel \
  --max-num-seqs auto \
  --gpus 4 --hours 4
```
`--seed-r0` strictly validates `panel_config.json` (benchmark, agent count, engine model/effort, agent prompts/sampling/thicket/oracle, `multi_initial` mode/k/instruction) and every Round 0 label/rationale before seeding. (Pass `--allow-partial-seed-r0` if the source has fewer items than target, or `--force-seed-r0` only if intentionally overriding config checks.)

### Resuming After Time Box (`exit code 124`)
Every reply is flushed line-by-line to `records_shard*.jsonl` with automatic torn-tail recovery on restart:
```bash
python scripts/launch_panel.py --resume /path/to/experiments/healthcare_10proto_100_<timestamp> --hours 4
```
- **Never `--resume` into an existing run directory after changing code, prompts, or protocol parameters** — cached replies would be replayed against new logic (or halt with a deterministic replay mismatch `RuntimeError`). Start a fresh output folder after code changes.

---

## 5. How to Read the Metrics & Analyze Results

After all shards finish, `launch_panel.py` automatically runs `scripts/panel_report.py <run>/panel` to produce `metrics.json`, `metrics.md`, and `decisions.jsonl`.

- **Always compare protocols on the `protocol` aggregator column** (`primary_aggregator: protocol`). It uses `dec:<id>` for native-decision protocols (`ranked_ballot`, `independent_audit`, `pairwise_tournament`, `sealed_appeals`) and `vote_then_judge` for voting protocols. Comparing `plurality` across all 11 will be misleading for native-decision protocols.
- **Note on Round 0 baseline:** With `orchestrator.on_initial: false` (matching the PDF's Ranked Top-2 config), Round 0 ties abstain under `vote_then_judge`/`protocol` (counted as wrong in overall accuracy; check `coverage` and `acc_covered` too).
- **Per-round tables:**
  - `debate` and `ranked_ballot` have rows for every round `0..5`.
  - Sparse-voting protocols (`courtroom`, `blind_lab`, `corridor_consults`, `dissent_hearing`, `mm_conference`, `evidence_board`, `pairwise_tournament`, `sealed_appeals`) show **Round 0** and **Final Round** (`R`) — this is intentional to prevent mid-protocol anchoring.
  - `independent_audit` (zero-vote) shows Round 0 and Round 2 (`protocol` aggregator accuracy).
- **Key dynamics fields in `metrics.json`:** `proposal_coverage`, `proposal_coverage_any_rank` (Top-2 ceiling), `headroom_any_rank` (`n` & `recovered`), `unanimous_wrong_gold_in_lower_rank` (`n` & `recovered`), `repair`, `repair_from_all_wrong`, `damage`, `label_changes`, `55` pairwise paired-bootstrap comparisons (`C(11, 2)`), and per-phase `calls`/`attempts`/`gen_tokens`/`total_gen_tokens`/`think_tokens`/`failed`.
- **Post-hoc analysis:** Load all calls, decisions, and metadata into pandas DataFrames via `steering_agents.panel.analysis.load_run("<run>/panel")`, or run `python scripts/panel_dynamics.py <run>/panel --protocol <id>` (supports both dense and sparse protocols).

---

## 6. Cluster Operational Caveats

- **GPU-hour budget:** All 11 protocols together emit ~185 calls/item (~18.5k calls for 100 items, ~7.5× a single `debate` run). At ~500 gen tok/s per GPU and ~1k tokens/call, 100 items take roughly **~10 GPU-hours** (~2.5–3 hours wall-clock on `--gpus 4`). The default `--hours 3` on 1 GPU will hit the time box — use `--gpus 4 --hours 4` (or plan to `--resume`).
- **Batch sizing:** `launch_panel.py` defaults to the cluster profile's `max_num_seqs` (e.g. 300/1000) unless you pass `--max-num-seqs auto` (which measures R0 prompts + max `proto.est_extra_tokens()` across all configured protocols).
- **Multi-GPU live metrics:** Sharded runs (`--gpus > 1`) skip per-round live metric refreshes and build the merged report once all shards finish (or manually via `python scripts/panel_report.py <run>/panel`).
- **`--rounds` CLI override:** Only affects protocols with configurable round counts (`debate`, `independent`, `ranked_ballot`); structured protocols validate their fixed round schedules.
- **Running on Qwen4 (`Qwen/Qwen4-35B-A3B`):** The shipped config targets `Qwen/Qwen3.8-27B`. To run on Qwen4, copy the `engine:` block from `configs/panel/healthcare_r10_qwen4.yaml` (`effort: low`, `max_tokens: 32768`, `gdn_prefill_backend: null`, `mtp_extra`, `env`, plus `--conda-env qwen4 --mem`) and generate a fresh Round 0.
- **Data privacy:** Run folders contain full item text in saved prompts (`experiments/` is gitignored) — never commit run outputs.

---

## 7. Review & Verification Summary

- **Codex Astra 6.3 (`gpt-6.3-astra`, medium):** Reviewed plugin foundation (3 passes → `PASS WITH MINOR NOTES`) and all 10 protocols in two parallel deep reviews; all P0/P1 findings resolved.
- **Claude Opus 5.6 (`--model opus --effort medium`):** Full-branch static review (`main..HEAD`, 28 files). Found **0 P0 blockers** and **8 P1s**, all fixed and regression-tested:
  1. `mm_conference`: replaced raw `leader_flawed`/`rival_flawed` codes in R4 vote with neutral option letters, shuffled option naming, removed `Leader:`/`Rival:` labels from judge view.
  2. Consistent tie-break judge restriction: added shared `tied_leaders()` helper and enforced tied-only `readout_fmt`/`parse_orchestrator` across `mm_conference`, `blind_lab`, `evidence_board`, `corridor_consults` (matching `courtroom` and `dissent_hearing`).
  3. `dissent_hearing`: removed `"minority"` popularity framing across all prompts and hearing records.
  4. `blind_lab`: tightened `_check_lab_disagreement()` so paraphrases and subset/extra-unit numbers (`"3x ULN"` vs `"3x ULN within 4–8 hours"`) do not false-flag `LAB DISAGREES`.
  5. `--seed-r0`: added strict validation of `engine`, `agents`, and `multi_initial.instruction` + required `panel_config.json` (with `--force-seed-r0` override) and added `--seed-r0` / `--expected-gen` passthrough to `scripts/launch_panel.py`.
  6. `scripts/panel_dynamics.py`: fixed sparse-voting `KeyError` and skipped empty final rows.
  7. `sealed_appeals`: delegated `requires_think()` to `DebateProtocol`.
  8. `evidence_board`: case-insensitive bullet ID matching for lowercase-label benchmarks + board-only option list in `post` prompts.
- **Automated checks passing:**
  - `tests/protocols_10_test.py` (14/14 integration + regression tests)
  - `tests/protocol_plugin_test.py` (9/9 adversarial plugin tests)
  - `tests/panel_test.py` (full legacy panel regression suite)
  - 4-flow CLI smoke test (`run_panel.py` full run, idempotent resume, 2-shard merge via `panel_report.py`, and `--seed-r0` run — 100% identical across all 300 decision rows, `per_round` metrics, and `dynamics`).
