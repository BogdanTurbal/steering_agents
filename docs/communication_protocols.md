# Round 1+ Communication Protocols & Plugin Architecture

This document defines:
1. **A consistent 10-field specification schema** for describing multi-agent communication protocols cleanly and unambiguously.
2. **All 10 selected Round 1+ communication setups** for our MedXpertQA panel evaluation suite (selected via blind cross-rating across Gemini Helium, Claude Opus 5.6, and GPT-6.3-Astra).
3. **The decoupled Round 0 → Round 1+ Protocol Plugin Architecture** for `steering_agents/panel/`, allowing any communication protocol to plug in independently after any Round 0 generator (`1-answer`, `ranked top-2`, `weight thicket`, `prompt thicket`, `oracle`) and run paired on the exact same cached Round 0 outputs.

---

## Empirical Motivation (`healthcare_panel_results_v4.pdf`)

On 100 MedXpertQA text questions (10 options `A–J`, 4 agents, Qwen3.8-27B thinking mode, 5 rounds, `vote_then_judge`):

| Result | R0 Vote | R5 Acc | R0 Ceiling | Key Takeaway |
|---|---:|---:|---:|---|
| Vanilla Debate (1 answer in R0) | 0.33 | 0.39 | 0.52 | Baseline |
| AC-Greedy Weight Thicket | 0.29 | 0.42 | 0.62 | Peaks at 0.44 (R2–R3), drops as wrong majorities absorb dissent |
| Named + Full Transcript / Shared `<think>` | 0.32–0.34 | 0.38–0.42 | 0.52–0.54 | Naming, full transcripts, and sharing `<think>` never help |
| Ranked Top-2, Hidden (8 flat votes) | 0.34 | 0.43 | 0.76 | Ceiling +24 pts, mostly wasted when shown as flat votes |
| **Ranked Top-2, Revealed** (grouped pairs in R1) | 0.34 | **0.49** | 0.77 | **Best result (+0.10 vs. Vanilla, 16 fixed / 1 broken)** |
| Oracle Agent (Agent 1 secretly told gold in R0) | 0.40 | 0.46 | 0.99 | Gives up gold on **54/99** questions in R1 under peer pressure |

**The Core Bottleneck:** Raising the Round 0 ceiling is easy (**76–79%** with Ranked Top-2; and when all 4 first choices are unanimously wrong, gold is in their second choices **50–65%** of the time). Converting that ceiling into accuracy is the bottleneck: across six runs, in every 3-vs-1 split, a **lone right dissenter wins only 7% of the time (6/84)** — identical to a **lone wrong dissenter (7%, 8/113)** — and every debate ends **51–59% unanimously wrong**.

Therefore, Round 0 (proposal generation / ceiling) must be cleanly decoupled from Round 1+ (communication & readout / headroom recovery).

---

## Part 1: Consistent Protocol Description Schema

Every communication protocol in this project is specified using the same **10 canonical fields** so setups are directly comparable and map 1-to-1 onto a `Protocol` plugin class:

| Field | What It Specifies |
|---|---|
| **1. `ID & Name`** | Stable plugin registry slug (`type`) and human-readable setup title. |
| **2. `Intuition`** | 1–2 sentence mental model of how agents interact from Round 1 to decision. |
| **3. `Hypothesis & Bottleneck`** | Exact scientific hypothesis tested and empirical failure mode targeted. |
| **4. `Round-0 Input Contract`** | How it consumes normalized `R0Record`s (`ranked top-2`, `1-answer`), plus explicit handling of `K = 1` (unanimous R0) and `K > 4` (large candidate pools). |
| **5. `Roles & Visibility`** | Who plays which role, and strictly what is **shown** vs. **hidden** (vote counts, rank tags, agent identities, case stem, earlier rounds). |
| **6. `Round-by-Round Flow`** | Exact schedule mapped to Runner rounds `r = 1..R` and subphases `rev:<id>:<subphase>` → `rev:<id>`. |
| **7. `Agent Outputs & Parsing`** | Exact JSON output schema per phase/subphase and graceful parse-failure behavior. |
| **8. `Deterministic State Transition`** | What `Protocol.apply()` stores in `proto_state` across rounds (must be deterministic for Runner resume replay). |
| **9. `Final Readout`** | How the panel's final answer is determined (`vote_then_judge`, custom `protocol` aggregator, or fresh jury/judge). |
| **10. `Call Budget, Risks & Diagnostics`** | R1+ LLM call count vs. Vanilla's 20, key failure modes on Qwen3.8-27B, and the diagnostic metric that proves whether the mechanism worked. |

---

## Part 2: The 10 Round 1+ Communication Protocols

### Master Comparison Matrix

| # | Plugin ID | Setup Name | Primary Mechanism | Vote Counts Shown? | Breaks `K = 1`? | R1+ Calls/Q | Final Readout |
|---:|---|---|---|:---:|:---:|:---:|---|
| 1 | `courtroom` | **The Courtroom** | Role-locked lawyers + fresh order-shuffled jury | Never | Yes (nominates rival) | 16 | Jury `vote_then_judge` |
| 2 | `blind_lab` | **The Blind Lab** | Context-free factual Q&A to an uncontaminated lab | Never | Yes (tests premises) | 17 | Panel `vote_then_judge` |
| 3 | `corridor_consults` | **Corridor Consults** | Three independent 1-on-1 consults restarting from R0 | Never (1 peer/meet) | No | 16 | Panel `vote_then_judge` |
| 4 | `dissent_hearing` | **The Dissent-First Hearing** | Minority speaks first; majority must restate & refute | Hidden in hearing | Yes (appointed rival) | 12–20 | Panel `vote_then_judge` |
| 5 | `mm_conference` | **Morbidity & Mortality Conference** | Symmetric hospital failure inquest on leader & rival | Leader only (for trial) | Yes | 16 | Panel `vote_then_judge` |
| 6 | `ranked_ballot` | **Persistent Ranked-Choice Ballot** | Multi-round ranked top-k differentials + slate funnel | Never | Indirect | 20 | IRV / Borda (`protocol`) |
| 7 | `evidence_board` | **The Evidence Board** | Option-indexed Pro/Con whiteboard with column caps | Never (opt. rank tag) | Yes (open columns) | 20–24 | Panel `vote_then_judge` |
| 8 | `independent_audit` | **The Independent Medical Audit** | Zero-debate per-option Falsifier + Matcher audit | Never (no debate) | No | ~7 (`2K`) | Rubric score + tie-break (`protocol`) |
| 9 | `pairwise_tournament` | **The Pairwise Tournament** | Swapped-order 1-vs-1 matches (`Round-Robin` / `Swiss`) | Never | Yes (nominates rival) | 12–20 | Points / Finals (`protocol`) |
| 10 | `sealed_appeals` | **Sealed Verdict & Appeals Court** | Seal R1 revealed verdict; 4 appeals; 3-of-4 to overturn | R1 revealed only | Yes (4 appeal angles) | 16–20 | 3-of-4 supermajority (`protocol`) |

*(All 10 protocols are specified for our standard `N = 4` panel unless noted; any protocol requiring `N = 4` explicitly validates `agents.n` in `validate()`. Across all 10 protocols: if `K = 0` (all R0 agents failed), protocols abstain cleanly with `{"failed": True}`; failed auxiliary calls are ignored cleanly without crashing `apply()`; all tie-breaks use seeded `random.Random(f"{run_id}|...")`; and prompts never leak `gold`, `meta`, or oracle provenance.)*

---

### Protocol 1: `courtroom` — The Courtroom

- **1. ID & Name:** `courtroom` — *The Courtroom*
- **2. Intuition:** Every candidate answer gets a defense lawyer who must argue for it regardless of personal belief, cross-examine rival briefs, and close by admitting its weakest point. Four fresh jurors who never saw Round 0 votes then read the anonymized trial record (in different candidate orders) and decide.
- **3. Hypothesis & Bottleneck:** Directly attacks the **54/99 oracle-abandonment** and **7% lone-dissenter** failure modes. If right answers die because their sole supporter capitulates in Round 1, role-locking lawyers so nobody can defect keeps the right answer strongly argued until verdict.
- **4. Round-0 Input Contract:**
  - Consumes deduplicated candidate set `C` (`K = |C|`) and optional R0 rationales as seed notes.
  - **Ranked Top-2 (`K = 2..8`):** Every distinct first and second choice gets a lawyer brief. If `K > 4`, lawyers are assigned up to 2 briefs each (or cap at top-4 diverse options via `max_candidates: 4`, keeping at least one `#2`-only option when available). If `K < 4`, spare agents act as extra cross-examiners.
  - **1-answer (`K = 1` unanimous):** One lightweight pre-call (`rev:courtroom:nominate`) asks an agent to name the single strongest rival from `A–J \ {c_1}` so there is always a contest.
- **5. Roles & Visibility:**
  - **Lawyers (R1–R3):** Assigned candidates preferably *not* matching their own R0 first choice. Never shown R0 vote counts or peer identities.
  - **Jurors (R4):** Fresh contexts (`a1..a4` with no R0/lawyer history). See the vignette + anonymized trial record (`Case 1..Case K`, shuffled per juror). Never see R0 votes, ranks, or lawyer identities.
- **6. Round-by-Round Flow (`R = 4` rounds):**
  - **Round 1 (`rev:courtroom:opening`):** Assigned lawyers write opening statements (strongest honest case for their candidate, citing stem findings; max ~120 words per brief).
  - **Round 2 (`rev:courtroom:crossexam`):** Each lawyer reads all opening statements and writes pointed attacks against the key claim of each rival case.
  - **Round 3 (`rev:courtroom:closing`):** Each lawyer answers the attacks on their own case and must explicitly state its single biggest remaining weakness.
  - **Round 4 (`rev:courtroom` — primary voting phase):** 4 fresh jurors read the complete anonymized courtroom transcript (per-juror shuffled candidate order) and cast private votes.
- **7. Agent Outputs & Parsing:**
  - `opening`: `{"briefs": [{"option": "D", "case": "<≤120 words>"}]}`
  - `crossexam`: `{"attacks": [{"target": "B", "attack": "<≤60 words>"}]}`
  - `closing`: `{"closings": [{"option": "D", "rebuttal": "<≤80 words>", "weakest_point": "<≤35 words>"}]}`
  - Final `rev:courtroom`: standard benchmark JSON `{"label": "<A-J>", "rationale": "<≤60 words>"}` (restricted to active options if `strict_pool: true`).
- **8. Deterministic State Transition:** `proto_state` stores `{pool, assignments, openings, attacks, closings}` deterministically seeded from `run.id`. Juror option permutations are seeded from `f"{run.id}|jury|{agent}"`.
- **9. Final Readout:** Standard `vote_then_judge` over the 4 juror ballots in Round 4 (orchestrator tie-break receives the anonymized courtroom summaries via `readout_view()`).
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `16 calls` (12 lawyer + 4 juror; +1 if `K = 1` nomination, +1 on tie).
  - **Main risk:** Qwen3.8 may argue wrong options just as fluently as right ones, causing jurors to reward rhetoric over clinical truth.
  - **Key diagnostic:** Oracle survival rate (does an oracle-seeded R0 beat 0.46 when its option cannot be abandoned?) and lone-right vs. lone-wrong jury win rate.

---

### Protocol 2: `blind_lab` — The Blind Lab

- **1. ID & Name:** `blind_lab` — *The Blind Lab*
- **2. Intuition:** When doctors disagree, they stop arguing and send neutral, standalone factual medical questions to an external lab. The lab does not know the patient, the answer choices, or who is asking; the panel then decides from the uncontaminated lab reports.
- **3. Hypothesis & Bottleneck:** Tests whether disagreements turn on 1–2 factual medical premises currently settled by social headcount, and whether **context-free factual recall** (completely unanchored from vignette framing and majority preference) breaks wrong consensus.
- **4. Round-0 Input Contract:**
  - **Ranked Top-2:** Round 1 agents read the deduplicated R0 candidates and rationales (no counts) and target questions that separate first and second choices.
  - **1-answer (`K = 1`):** Agents write factual questions testing the key medical assumptions on which the sole proposed answer depends.
- **5. Roles & Visibility:**
  - **Order writers (R1):** See vignette + deduplicated R0 rationales (no vote counts, no names). Forbidden from naming the patient or options inside their questions.
  - **Clerk (R1 subphase):** 1 base-model call merges duplicates, strips leading wording, and selects up to `Q = 4` clean standalone factual questions.
  - **Blind Lab (R2):** Two independent fresh contexts per question (`2Q ≤ 8` calls). See **ONLY** the standalone factual question — zero vignette, zero options A–J, zero peer answers!
  - **Panel voters (R3):** See vignette + count-free R0 rationales + lab reports (pairs that disagree are explicitly flagged `"LAB DISAGREES"` with both answers shown).
- **6. Round-by-Round Flow (`R = 3` rounds):**
  - **Round 1, subphase 1 (`rev:blind_lab:orders`):** 4 agents each submit up to 2 neutral factual medical questions (`4` calls).
  - **Round 1, subphase 2 (`rev:blind_lab:clerk`):** 1 clerk call deduplicates, neutralizes wording, and returns up to 4 final lab questions (`1` call).
  - **Round 2 (`rev:blind_lab:lab`):** 2 independent blind lab calls answer each clerk-approved question (`≤8` calls, agents `lab_q1_1`, `lab_q1_2`, ...).
  - **Round 3 (`rev:blind_lab` — primary voting phase):** 4 panel agents read the case, count-free R0 rationales, and lab reports, note which candidates each lab result supports or rules out, and vote privately (`4` calls).
- **7. Agent Outputs & Parsing:**
  - `orders`: `{"questions": ["<neutral factual medical question>", ...]}` (max 2; regex-filtered for option-letter leaks).
  - `clerk`: `{"questions": ["<q1>", "<q2>", "<q3>", "<q4>"]}` (1–4 items).
  - `lab`: `{"answer": "<≤60 words direct factual answer>", "confidence": "high|medium|low"}`.
  - Final `rev:blind_lab`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{raw_orders, lab_questions, lab_reports}` (matching pair answers into agreed vs. `"LAB DISAGREES"` deterministically).
- **9. Final Readout:** Standard `vote_then_judge` over Round 3 ballots.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `17 calls` (`4 + 1 + 8 + 4`, +1 on tie).
  - **Main risk:** Because the lab runs on the same Qwen3.8 model, shared parametric misconceptions may be repeated with authoritative-looking confidence; the clerk could also drop the single decisive question.
  - **Key diagnostic:** Accuracy gain on questions where the two blind lab replicates agree vs. disagree; fraction of unanimous-wrong R0 cases flipped by a lab fact.

---

### Protocol 3: `corridor_consults` — Corridor Consults

- **1. ID & Name:** `corridor_consults` — *Corridor Consults*
- **2. Intuition:** There is no group meeting. Each doctor holds three separate private 1-on-1 consults — one with each colleague — always starting fresh from Round 0 so opinions don't cascade across meetings, writes a brief private note after each consult, and votes alone at the end.
- **3. Hypothesis & Bottleneck:** Cleanest causal test of **simultaneous majority exposure**. If the 7% lone-dissenter collapse happens because an agent sees a 3-vs-1 wall all at once, replacing it with three isolated 1-vs-1 meetings gives the dissenter 1-on-1 parity in every encounter and lets majority members hear the dissent without allies present.
- **4. Round-0 Input Contract:**
  - **Ranked Top-2:** Each partner brings their honest grouped Round 0 pair (`most likely X; next most probable Y` + rationales) — directly preserving the structure that reached `0.49`!
  - **1-answer:** Each partner brings their single Round 0 answer and rationale.
  - **`K = 1` unanimous:** Still runs (partners verify each other's rationales 1-on-1), though gains come primarily from `K ≥ 2` splits.
- **5. Roles & Visibility:**
  - **Consults (R1–R3):** Fixed 1-factorization of $K_4$ (seeded slot permutation per item): R1 `(a1↔a2, a3↔a4)`, R2 `(a1↔a3, a2↔a4)`, R3 `(a1↔a4, a2↔a3)`. In every consult, agent `a` sees **only** its own Round 0 output and its current partner's Round 0 output (anonymous `"Colleague"`). Neither sees earlier consult notes or other agents.
  - **Final Vote (R4):** Each agent sees the vignette, its own Round 0 output, and **its own 3 private consult notes** (no peer votes, no final tally).
- **6. Round-by-Round Flow (`R = 4` rounds):**
  - **Rounds 1–3 (`rev:corridor_consults:c1`, `c2`, `c3`):** 4 parallel 1-on-1 consult calls per round (`12` calls). Each agent writes its partner's strongest point, weakest point, and provisional take.
  - **Round 4 (`rev:corridor_consults` — primary voting phase):** 4 parallel private votes from vignette + own R0 + own 3 consult notes (`4` calls).
- **7. Agent Outputs & Parsing:**
  - `c1..c3`: `{"partner_best_point": "<≤35 words>", "partner_weakest_point": "<≤35 words>", "provisional_label": "<A-J>", "changed": true|false}`.
  - Final `rev:corridor_consults`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{pairings, notes: {agent: [note1, note2, note3]}}` built deterministically from `run.id`.
- **9. Final Readout:** Standard `vote_then_judge` over Round 4 ballots.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `16 calls` (`12` consults + `4` votes; cheapest context length of all multi-round setups because every consult reads only 1 peer).
  - **Main risk:** Three notes favoring the same wrong answer can reconstruct the 3-vs-1 majority inside Round 4, merely delaying collapse.
  - **Key diagnostic:** Compare flip rates *inside* single 1-on-1 consults (`provisional_label`) vs. *at* Round 4 (reveals immediately whether conformity happens 1-on-1 or only when 3 notes aggregate!).

---

### Protocol 4: `dissent_hearing` — The Dissent-First Hearing

- **1. ID & Name:** `dissent_hearing` — *The Dissent-First Hearing*
- **2. Intuition:** The minority speaks first and states the single claim its answer depends on. The majority is not allowed to vote until each majority member has restated the dissent accurately in their own words, let the dissenter correct any misreadings, and explicitly refuted or conceded that key claim.
- **3. Hypothesis & Bottleneck:** Directly attacks the **7% lone-right vs. 7% lone-wrong symmetry**. Majority members may ignore a dissenter simply because agreement among peers looks sufficient. Forced comprehension (steelman restatement + explicit refute/concede) tests whether right dissent separates from wrong dissent once genuinely processed.
- **4. Round-0 Input Contract:**
  - **Leader & Dissent Selection (deterministic):**
    - `Leader` = plurality R0 first choice (tie-break: R0 rank-weighted score, then seeded deterministic choice).
    - `Dissent` = highest-supported option `≠ Leader`: if first choices split, the leading minority first choice; if all 4 first choices agree (**Ranked Top-2 unanimous-wrong trap!**), the most frequent **second choice** becomes the dissent (directly targeting the 50–65% gold-in-second-choice cases!).
    - If `K = 1` (1-answer unanimous): one agent is appointed to nominate and argue the strongest alternative from `A–J \ {Leader}`.
  - `Dissenter` agent = one agent who proposed `Dissent` (or appointed agent if `K = 1`). Remaining 3 agents = `Reviewers`.
- **5. Roles & Visibility:**
  - No headcounts or peer vote totals are ever mentioned; citing agreement count is explicitly forbidden.
  - Optional `hearings: 1 | 2` config parameter (1 hearing = 12 calls; 2 sequential hearings for the top-2 alternatives = 20 calls).
- **6. Round-by-Round Flow (`R = 5` rounds for 1 hearing):**
  - **Round 1 (`rev:dissent_hearing:present` — 1 call):** `Dissenter` writes the sharpest case for `Dissent` and names the **one key claim** on which it hinges.
  - **Round 2 (`rev:dissent_hearing:restate` — 3 calls):** Each of the 3 `Reviewers` restates the dissent fairly in their own words and identifies the exact point they reject (or agree with).
  - **Round 3 (`rev:dissent_hearing:correct` — 1 call):** `Dissenter` sees the 3 anonymized restatements, corrects any misreadings, and replies directly to the objections.
  - **Round 4 (`rev:dissent_hearing:answer` — 3 calls):** Each `Reviewer` sees the corrected dissent and must output a direct ruling on the key claim (`REFUTED` with stem/medical proof OR `CONCEDED`).
  - **Round 5 (`rev:dissent_hearing` — 4 calls, primary voting phase):** All 4 agents read the completed hearing exchange and vote privately (`label` + whether the dissent's key claim was refuted).
- **7. Agent Outputs & Parsing:**
  - `present`: `{"dissent_label": "<A-J>", "case": "<≤100 words>", "key_claim": "<≤35 words>"}`
  - `restate`: `{"restatement": "<≤60 words>", "objection": "<≤60 words>"}`
  - `correct`: `{"corrections": "<≤80 words>", "reply": "<≤80 words>"}`
  - `answer`: `{"verdict": "REFUTED|CONCEDED", "reason": "<≤60 words>"}`
  - Final `rev:dissent_hearing`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}` (+ optional `key_claim_refuted: true|false`).
- **8. Deterministic State Transition:** `proto_state` stores `{leader, dissent, dissenter_agent, reviewers, presentation, restatements, correction, answers}`.
- **9. Final Readout:** Standard `vote_then_judge` over Round 5 ballots.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `12 calls` for 1 hearing (`1+3+1+3+4`), or `20 calls` if `hearings: 2`.
  - **Main risk:** Could boost *wrong* dissenters just as much as right dissenters (turning conformity into contrarianism).
  - **Key diagnostic:** Asymmetric win-rate gap `P(right dissent wins) - P(wrong dissent wins)` (baseline is `7% - 7% = 0%`).

---

### Protocol 5: `mm_conference` — The Morbidity and Mortality Conference

- **1. ID & Name:** `mm_conference` — *The Morbidity and Mortality Conference*
- **2. Intuition:** Like a hospital M&M review after an adverse outcome, the panel assumes its leading Round 0 answer turned out to be wrong and investigates what clue was missed — then flips and runs the exact same hostile inquest on the main alternative before comparing which failure story holds up.
- **3. Hypothesis & Bottleneck:** Directly attacks the **51–59% unanimous-wrong floor** where ordinary "verify" prompts fail to dislodge a mistake nobody seriously questions. Running a **symmetric second inquest** on the main challenger tests whether balanced premortem skepticism breaks wrong consensus without breaking already-right consensus.
- **4. Round-0 Input Contract:**
  - **Leader selection:** Plurality R0 first choice (tie-break: R0 rank-weighted score, then deterministic choice).
  - **Ranked Top-2:** Second choices are listed anonymously in Round 1 as candidate explanations of what might have been missed (no counts).
  - **1-answer (including `K = 1` unanimous!):** Works natively — Round 1 forces agents to scan all of `A–J` to propose what the real answer would be if `Leader` failed.
- **5. Roles & Visibility:**
  - Every inquest is explicitly framed as a **hypothetical diagnostic exercise** (*"This is a standard M&M exercise, not evidence that the answer is wrong"*).
  - Vote counts are never revealed; Round 3 reports are anonymized and shuffled.
- **6. Round-by-Round Flow (`R = 4` rounds):**
  - **Round 1 (`rev:mm_conference:inquest_leader` — 4 calls):** *"Suppose `{Leader}` proved wrong. Which clue in the case was missed or misread, and what is the strongest replacement answer?"*
  - **Round 2 (`rev:mm_conference:inquest_rival` — 4 calls):** Take `Rival` = most frequently nominated replacement from Round 1 (tie-break: R0 support, then deterministic; if no replacement ≠ Leader, pick strongest R0 runner-up). Run the exact same inquest on `Rival`: *"Suppose `{Rival}` proved wrong. What flaw rules it out?"*
  - **Round 3 (`rev:mm_conference:compare` — 4 calls):** Agents see the anonymized Round 1 and Round 2 inquest reports side by side and evaluate which failure story is grounded in actual case facts vs. invented assumptions.
  - **Round 4 (`rev:mm_conference` — 4 calls, primary voting phase):** Agents vote privately for `Leader`, `Rival`, or any other option raised.
- **7. Agent Outputs & Parsing:**
  - `inquest_leader` / `inquest_rival`: `{"missed_clue": "<≤40 words>", "failure_story": "<≤60 words>", "replacement": "<A-J>"}`.
  - `compare`: `{"better_grounded_inquest": "leader_flawed|rival_flawed|neither", "analysis": "<≤80 words>"}`.
  - Final `rev:mm_conference`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{leader, rival, leader_reports, rival_reports, comparisons}`.
- **9. Final Readout:** Standard `vote_then_judge` over Round 4 ballots.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `16 calls` (`4 × 4`, +1 on tie).
  - **Main risk:** Qwen3.8 may treat the Round 1 premortem as an implicit hint that `Leader` is truly wrong, spiking `broken` (right → wrong) counts.
  - **Key diagnostic:** `fixed / broken` ratio specifically split into (a) R0 unanimously wrong items vs. (b) R0 initially correct items.

---

### Protocol 6: `ranked_ballot` — The Persistent Ranked-Choice Ballot

- **1. ID & Name:** `ranked_ballot` — *The Persistent Ranked-Choice Ballot (Multi-Round Borda / IRV)*
- **2. Intuition:** Never force doctors to collapse to a single letter until the very end. In every round, each doctor maintains an ordered top-3 (or top-2) differential diagnosis while the panel gradually trims the weakest options behind the scenes and decides via ranked-choice voting (Instant Runoff / Borda).
- **3. Hypothesis & Bottleneck:** Extends our strongest empirical lead (`Ranked top-2, revealed = 0.49`), which currently collapses back to 1-answer debate after Round 1 even though runner-ups contain gold **50–65%** of the time when first choices are unanimously wrong. Tests whether keeping ranked uncertainty alive across all 5 rounds prevents early pressure from deleting gold.
- **4. Round-0 Input Contract:**
  - **Ranked Top-2 (`k = 2`):** Feeds directly into Round 1 rankings (if protocol `k = 3`, agents add a 3rd ranked option in Round 1).
  - **1-answer (`k = 1`):** Enters at rank 1; Round 1 asks each agent to expand into a ranked top-`k` differential incorporating peer candidates.
  - **`K = 1`:** Agents still produce a ranked top-`k` differential from `A–J` in Round 1, naturally expanding the candidate pool.
- **5. Roles & Visibility:**
  - Every round `r = 1..5`, each agent sees its own previous ranked list plus the **deduplicated surviving active slate `A_r`** (shuffled, 1 random representative rationale per option from its highest-ranked endorser; **Borda scores and vote counts strictly hidden**).
  - Optional `reveal_rank_tags: true` marks options `[primary]` vs `[secondary]` without counts.
- **6. Round-by-Round Flow (`R = 5` rounds):**
  - **Slate funnel schedule (hidden Borda points `w_j = k - j`, `funnel: true|false`):** R1 unrestricted `A–J` → R2 top `≤6` by R1 Borda → R3 top `≤4` → R4 top `≤3` → R5 top `≤2` (or 3 on ties).
  - **Rounds 1–5 (`rev:ranked_ballot` — 4 calls/round):** Each agent emits an ordered list of `min(k, |A_r|)` distinct options from `A_r`, each with a short rationale (`≤30 words`). Top-level `"label"` is populated with `answers[0]["label"]` so per-round metrics work natively.
- **7. Agent Outputs & Parsing:**
  - `{"answers": [{"label": "<A-J>", "rationale": "<≤30 words>"}, ...]}` (strictly distinct valid labels in `A_r`; parsed into `{"label": ans[0]["label"], "rationale": ans[0]["rationale"], "answers": ans}`).
- **8. Deterministic State Transition:** `proto_state` stores `{k, active_slate_per_round, borda_history, irv_trace}`.
- **9. Final Readout:** Authoritative `protocol` decision computed deterministically from Round 5 ballots via **Instant-Runoff Voting (IRV)** (iteratively eliminate lowest rank-1 label, transfer ballots to next surviving rank; exact tie broken by Borda, then orchestrator judge restricted to tied options). **Borda winner** and **Rank-1 `vote_then_judge`** are logged side-by-side at $0 extra cost!
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `20 calls` (`4 × 5`, +1 on exact tie).
  - **Main risk:** Hidden Borda pruning in R2–R3 could drop a lone-dissenter gold answer if `funnel: true` is too aggressive; agents may lazily copy rank 2/3 verbatim.
  - **Key diagnostic:** Comparison of IRV vs. Borda vs. Rank-1 on the *same* R5 ballots, plus gold promotion rate (R0 rank-2 → R5 winner).

---

### Protocol 7: `evidence_board` — The Evidence Board

- **1. ID & Name:** `evidence_board` — *The Evidence Board*
- **2. Intuition:** The panel shares a clinical whiteboard with one column per candidate answer. Agents post stem-cited arguments *for* and *against* options and challenge questionable entries; nobody ever sees who wrote an entry or how many peers back an option.
- **3. Hypothesis & Bottleneck:** Tests the core pro/con argument-board hypothesis: if lone right dissenters fail because agents react to 3-vs-1 headcount rather than argument strength, deduplicating arguments into equal-capacity option columns should break the 7% vs. 7% symmetry.
- **4. Round-0 Input Contract:**
  - **Ranked Top-2:** Every distinct first and second choice gets a column. Configurable `reveal_rank_tags: false | true` (if `true`, column header shows `[primary]` / `[secondary]` / `[both]` — never counts — testing whether the board stacks with Ranked Top-2 Revealed's `+0.06` signal!).
  - **1-answer:** Every distinct answer gets a column; if `K = 1` (unanimous), agents are explicitly permitted to open 1 new column from `A–J` in Round 1.
- **5. Roles & Visibility:**
  - **Strict anti-popularity-leak rules:** Columns appear in per-agent shuffled order; **hard cap `max_per_col: 3` FOR and `3` AGAINST entries per column**; **no authorship, no vote counts, no peer provisional votes**.
  - **Deduplication (`merge_mode: "deterministic" | "clerk"`):** Default deterministic Python merge (Jaccard dedup + max 1 new bullet per column per side per round, 0 clerk calls, 20 total calls!) with optional `clerk` mode (1 base-model call/round merging duplicates without dropping specifics, 24 calls).
- **6. Round-by-Round Flow (`R = 5` rounds):**
  - **Opening (`init_state`):** Seed each column with 1 deduplicated FOR entry from Round 0 rationales.
  - **Rounds 1–3 (`rev:evidence_board:post` — 4 calls/round, + optional `rev:evidence_board:clerk`):** Each agent posts 1 stem-cited `FOR` entry for one option, 1 stem-cited `AGAINST` entry for another, and optionally 1 `CHALLENGE` targeting an existing entry ID (`D-F1`, `B-A2`).
  - **Round 4 (`rev:evidence_board:vet` — 4 calls):** Each agent reviews all challenged entries and marks each `STANDS` or `FALLS` with a 1-line clinical reason. Entries marked `FALLS` by ≥3/4 agents are tagged `[CONTESTED/WEAKENED]` (kept visible with the counter-note — never erased, so a wrong majority cannot silently wipe out a true lone claim!).
  - **Round 5 (`rev:evidence_board` — 4 calls, primary voting phase):** Agents vote privately from the finished board.
- **7. Agent Outputs & Parsing:**
  - `post`: `{"for": {"option": "D", "text": "<≤25 words, cite case>"}, "against": {"option": "B", "text": "<≤25 words>"}, "challenge": {"target_id": "B-F1", "text": "<≤25 words>"} | null}`.
  - `vet`: `{"rulings": [{"target_id": "B-F1", "verdict": "STANDS|FALLS", "reason": "<≤20 words>"}]}`.
  - Final `rev:evidence_board`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{columns: {opt: {for: [...], against: [...]}}, next_id}` with deterministic IDs (`D-F1`, `D-A1`) and nested challenge/vetting notes.
- **9. Final Readout:** Standard `vote_then_judge` over Round 5 ballots (plus `readout_view()` passes the finished board to the tie-break orchestrator).
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `20 calls` (deterministic merge) or `23 calls` (3 clerk rounds: `12 post + 3 clerk + 4 vet + 4 final`, +1 on tie).
  - **Main risk:** Popularity can still leak through column fullness if caps aren't enforced, or all options can accumulate plausible-sounding bullets ("false symmetry").
  - **Key diagnostic:** Compare `reveal_rank_tags: false` vs. `true` paired on the same Ranked Top-2 R0, and measure whether `CHALLENGE` + `STANDS/FALLS` improves lone-right win rate above 7%.

---

### Protocol 8: `independent_audit` — The Independent Medical Audit (Zero-Debate Control)

- **1. ID & Name:** `independent_audit` — *The Independent Medical Audit (Zero-Debate Falsification)*
- **2. Intuition:** Cancel the group meeting altogether. Send every unique Round 0 candidate to two isolated auditors — a Falsifier trying to prove it is an exam trap, and a Matcher checking what findings strictly require it — and pick the highest-scoring option without anyone ever seeing peer votes.
- **3. Hypothesis & Bottleneck:** Directly implements and tests Next Step (i) of `healthcare_panel_results_v4.pdf`: **does pure, social-pressure-free per-option verification beat multi-round debate?** Also serves as an ultra-cheap (~7 calls/Q) zero-communication benchmark.
- **4. Round-0 Input Contract:**
  - Consumes **only** the unique candidate set `C` (`K = |C|`) from Round 0 (using `ctx.item_input` to render the vignette stem + single target option without revealing rival options). Strips all rationales, vote counts, and ranks.
  - **`K = 1`:** Deterministic pass-through (`0` LLM calls; skips R1 & R2 with explicit `done:independent_audit` markers, emits `dec:independent_audit` = `c_1`, and sets `orchestrator_policy = "never"`).
- **5. Roles & Visibility:**
  - **Auditors (R1):** Completely isolated per candidate (`audit_<opt>_falsify`, `audit_<opt>_match`). Each sees only the vignette + **one** candidate option. Zero peer context, zero other options flagged as rivals.
  - **Runoff judge (R2, conditional):** Sees only the vignette + the 2 tied candidates' concatenated audit bullets (randomized order, no votes).
- **6. Round-by-Round Flow (`R = 2` rounds):**
  - **Round 1 (`rev:independent_audit:audit` — `2K` parallel calls):** For each `c ∈ C`, run:
    - *Falsifier:* Assume `c` is an exam trap; list verbatim contradictions, wrong management step, missing required clues, and whether there is a fatal flaw.
    - *Matcher:* List verbatim findings strictly requiring `c` vs. merely tolerating `c`, plus a `0–4` support score.
  - **Deterministic scoring (`apply`):** `S(c) = 1.0*|specific_supports| + 0.5*support_score - 2.5*|hard_contradictions| - 1.0*|missing_required_clues| - 3.0*1[wrong_target_step] - 4.0*1[fatal_flaw]` (if either role call fails, compute from the surviving role and flag `partial_audit`).
  - **Round 2 (`rev:independent_audit:runoff` — `0` or `1` call):** Triggered **only** if top-2 scores satisfy `S(c_1) - S(c_2) ≤ 1.0`. One blind judge compares only the top-2 audit cards.
- **7. Agent Outputs & Parsing:**
  - `audit` (falsifier): `{"option": "D", "hard_contradictions": [...], "wrong_target_step": false, "missing_required_clues": [...], "fatal_flaw": false}`.
  - `audit` (matcher): `{"option": "D", "specific_supports": [...], "support_score": 0..4}` (lists capped at 3–4 short strings).
  - `runoff`: standard `{"label": "<c_1|c_2>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{pool, audits: {opt: {falsify, match}}, scores: {opt: float}, top2_tie: bool, runoff}`.
- **9. Final Readout:** Authoritative `protocol` decision (`argmax S(c)`, overridden by Round 2 `runoff` when triggered). No peer voting.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `2K` calls (+ `~0.3` runoff) — avg **`~7.3` calls/Q** on Ranked Top-2 (~0.37× Vanilla!).
  - **Main risk:** Absolute rubric weights may mis-calibrate broad diagnoses vs. narrow treatments, and a single hallucinated `fatal_flaw` at `temp=1.0` can sink gold.
  - **Key diagnostic:** Headroom recovery vs. cost (`accuracy per call`) and false-fatal-flaw rate on gold candidates.

---

### Protocol 9: `pairwise_tournament` — The Pairwise Tournament

- **1. ID & Name:** `pairwise_tournament` — *The Pairwise Tournament (Swapped-Order 1-vs-1 Matches)*
- **2. Intuition:** Candidate answers play symmetric one-on-one matches (*"Which of these two fits this patient better, and what single finding decides it?"*) with option order swapped across judges and zero vote counts shown. Small pools play full Round-Robin; large pools (5–8 candidates) play a compact Swiss-to-Finals bracket to stay within 20 calls.
- **3. Hypothesis & Bottleneck:** Tests whether Qwen3.8 is much better at **binary contrastive discrimination** (`X vs. Y`) than weighing 4–10 options alongside peer opinions. Automatically gives a unanimous-wrong runner-up (0/4 first votes, 1/4 second vote) a symmetric 50/50 match against the consensus trap.
- **4. Round-0 Input Contract:**
  - Deduplicates `C` (`K = |C|`) and shuffles uniformly at random (counts discarded; 1 representative R0 rationale per option).
  - **`K = 1`:** 4 agents nominate a challenger from `A–J \ {c_1}` (`rev:pairwise_tournament:nominate`, +4 calls); top challenger enters a 2-option match.
  - **`K ∈ {2, 3, 4}` (Full Round-Robin):** Every unordered pair plays a 2-judge swapped-order match (`(X,Y)` and `(Y,X)`). Split matches get a 2-judge tiebreak in Round 2 (total `2–18` calls).
  - **`K ∈ {5..8}` (Swiss Bracket — keeps budget ≤20 calls while preserving all 8 Ranked Top-2 candidates!):**
    - R1: 4 swapped-order single-judge/pair Swiss matches (`8 → 4` or top-4 by Swiss points across 8 calls).
    - R2: Top-4 semifinal pairs (swapped order, 2 judges/match = `4` calls) + Finals (R3, 4 agents = `4` calls).
- **5. Roles & Visibility:**
  - Match judges see ONLY the vignette + `Option 1` (with 1 anonymous R0 rationale) + `Option 2` (with 1 anonymous R0 rationale).
  - Every paired match reverses presentation order (`(X,Y)` vs `(Y,X)`) to cancel Qwen3.8's option-order bias. Vote counts and agent names are never shown.
- **6. Round-by-Round Flow (`R = 3` rounds):**
  - **Round 1 (`rev:pairwise_tournament:m1`):** All Round-Robin matches (`K ≤ 4`, 2 swapped judges/pair) or Swiss Round 1 pairs (`K = 5..8`).
  - **Round 2 (`rev:pairwise_tournament:m2`):** Tiebreak rematches on split R1 pairs (`K ≤ 4`, 2 other agents seeing both R1 deciding factors) OR Semifinals (`K = 5..8`).
  - **Round 3 (`rev:pairwise_tournament` — 4 calls, primary voting phase):** **Championship Final** — all 4 agents independently judge the top-2 finalists (2 agents see `(F1, F2)`, 2 see `(F2, F1)`, with the top accumulated deciding factor for each side).
- **7. Agent Outputs & Parsing:**
  - `m1`, `m2`: `{"winner": "<X|Y>", "deciding_finding": "<≤40 words, verbatim clue>", "margin": "clear|narrow"}` (strict validation: `winner` must be one of the two options in the match).
  - Final `rev:pairwise_tournament`: standard `{"label": "<F1|F2>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{pool, schedule, matches, points, finalists}` computed deterministically from `run.id`.
- **9. Final Readout:** Standard `vote_then_judge` over the Round 3 Championship Final (`F1 vs. F2`), with Copeland / Round-Robin points logged in `proto_state` and exposed as the `protocol` aggregator readout (`mode: "finals" | "points"`).
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `6–16 calls` for `K ≤ 3`; `16–28 calls` for `K = 4` (12 R1 + up to 12 split rematches + 4 finals; cap rematches at 1 judge/split for ≤22 calls); `16–20 calls` for `K = 5..8` (Swiss bracket).
  - **Main risk:** Shared model blind spots can let a familiar wrong distractor win every match; for `K = 5..8`, an early Swiss upset can drop gold before the finals.
  - **Key diagnostic:** Position-swap agreement rate (`(X,Y)` vs `(Y,X)` consistency) and gold survival rate into Round 3 finals.

---

### Protocol 10: `sealed_appeals` — The Sealed Verdict and Appeals Court

- **1. ID & Name:** `sealed_appeals` — *The Sealed Verdict and Appeals Court*
- **2. Intuition:** Lock in an initial verdict using the proven `Ranked top-2, revealed` step, seal it, and hand the case to an independent appeals court whose sole job is to test four specific grounds for reversal — overturning the sealed verdict only if at least 3 of 4 final reviewers agree on the same replacement.
- **3. Hypothesis & Bottleneck:** Combines our strongest empirical baseline (`0.49` from Ranked Top-2 Revealed) with the observation that unrestricted later debate destroys right answers (`AC-Greedy` drops `-2` pts after R3; `Two correct, explained` breaks 6). Tests whether **conservative, structured appeals** add fixes on unanimous-wrong items while protecting initially correct verdicts from conformity drift.
- **4. Round-0 Input Contract:**
  - **Ranked Top-2:** Round 1 uses the exact grouped revealed format (`Your answers: most likely X; next most probable Y` + `Peer 1..3`) that reached `0.49`.
  - **1-answer:** Round 1 uses standard anonymous peer verification to form the provisional verdict; Round 2 appeals still search `A–J` for overlooked alternatives (works cleanly even when `K = 1` unanimous!).
- **5. Roles & Visibility:**
  - **Round 1:** Agents see grouped R0 answers (revealed). Provisional verdict `V_0` is sealed via `vote_then_judge` (if tied, 1 tie-break call seals `V_0`).
  - **Rounds 2–5 (Appeals Court):** Fresh contexts receive `V_0` **without its vote count or R1 transcript**.
- **6. Round-by-Round Flow (`R = 5` rounds):**
  - **Round 1 (`rev:sealed_appeals:r1` — 4 calls, + optional `rev:sealed_appeals:r1_tie`):** Produce provisional verdict `V_0` (using revealed R0 structure).
  - **Round 2 (`rev:sealed_appeals:appeal` — 4 calls):** Four fresh appellants inspect `V_0` along **4 distinct failure angles**:
    1. *Better neglected alternative* (especially R0 runner-ups)
    2. *False medical fact or mechanism* relied on by `V_0`
    3. *Wrong clinical question / management step* answered by `V_0`
    4. *Overlooked exception, contraindication, or pertinent negative*
    Each either proposes a specific replacement option + argument OR returns `"uphold"` (no credible grounds for reversal).
  - **Round 3 (`rev:sealed_appeals:defense` — up to 4 calls; skipped for `"uphold"` appeals):** Each filed appeal goes to a different fresh agent who tests whether `V_0` withstands the challenge and pinpoints where the appeal succeeds or fails.
  - **Round 4 (`rev:sealed_appeals:select` — 4 calls; skipped if 0 appeals filed):** Four fresh reviewers read all appeals + defenses and nominate the single strongest replacement option (or `"uphold"`). The most frequently nominated replacement `R*` advances to Round 5 (if `"uphold"` wins or no replacement is nominated, Round 5 is skipped and `V_0` stands immediately!).
  - **Round 5 (`rev:sealed_appeals` — 4 calls, primary voting phase; or instant uphold):** Four fresh reviewers judge `V_0` vs. `R*` using the vignette, relevant R0 rationales, the winning appeal, and its defense.
- **7. Agent Outputs & Parsing:**
  - `r1` / `r1_tie`: standard `{"label": "<A-J>", "rationale": "<≤60 words>"}`.
  - `appeal`: `{"action": "appeal|uphold", "replacement": "<A-J>|null", "grounds": "<≤80 words>"}`.
  - `defense`: `{"stands_against_appeal": true|false, "rebuttal": "<≤80 words>"}`.
  - `select`: `{"action": "advance|uphold", "replacement": "<A-J>|null", "reason": "<≤50 words>"}`.
  - Final `rev:sealed_appeals`: standard `{"label": "<V_0|R*>", "rationale": "<≤60 words>"}`.
- **8. Deterministic State Transition:** `proto_state` stores `{provisional_verdict, appeals, defenses, winning_replacement, overturned}` (all tie-breaks deterministic from `run.id`).
- **9. Final Readout:** Authoritative `protocol` decision uses the **3-of-4 supermajority rule**: `V_0` is overturned **only if ≥3 of 4** Round 5 reviewers pick `R*` (a 2–2 split preserves `V_0`; if Round 5 was skipped, `V_0` stands directly). Standard `vote_then_judge` on Round 5 is also logged for comparison.
- **10. Call Budget, Risks & Diagnostics:**
  - **Budget:** `8–20 calls` (`8` calls when 0 appeals are filed: 4 R1 + 4 R2; `12–16` calls when appeals fail R4 selection; `20` calls when a replacement reaches R5; +1 conditional R1 tie-break; sets `orchestrator_policy = "never"` because R5 uses the 3-of-4 supermajority rule).
  - **Main risk:** The 3-of-4 bar may overly protect wrong provisional verdicts, OR overly eager appellants could manufacture persuasive bogus reversals.
  - **Key diagnostic:** Appeal precision (`correct reversals / total reversals`) and net `fixed - broken` delta relative to Round 1's sealed `V_0`.

---

## Part 3: Decoupled Round 0 → Round 1+ Protocol Plugin Architecture

### 1. Design Principles
1. **Strict Round 0 / Round 1+ Separation:** Round 0 runs once using only the benchmark + agent/thicket/multi-initial configuration (`base_systems`, never mutated by any Round 1+ protocol). Any Round 1+ protocol receives normalized, immutable `R0Record`s and injects its own roles/identity/formatting exclusively in Round 1+.
2. **One Round 0, Many Protocols (Zero Variance Paired Comparisons):**
   - **In a single run:** `protocols: [...]` runs all listed protocols side by side on the exact same `st["initial"]`.
   - **Across separate runs:** `--seed-r0 <prev_run_dir_or_jsonl>` pre-populates `phase == "initial"` records from a previous run's saved Round 0 into the new run so new protocols can be benchmarked later with **zero Round 0 compute and zero Round 0 sampling drift**.
3. **100% Backwards Compatibility:** Every existing YAML config (`debate`, `independent`, `multi_initial` hidden/revealed, `transcript`, `thicket`, `prompt_thicket`, `oracle`, `peers.think`, GEPA `revise_template`) continues running identically with zero breaking changes.
4. **Deterministic Resume by Replay:** Because `Runner` (`steering_agents/mas.py`) replays `app.apply()` over cached `records_shard*.jsonl` on resume, every protocol's `init_state()` and `apply()` must be **pure and deterministic** (using `random.Random(f"{run_id}|...")` for any shuffling).

### 2. Canonical Data Contract (`steering_agents/panel/protocols/base.py`)

```python
# Normalized Round-0 view passed read-only to every protocol:
# r0: dict[agent_id, R0Record]
R0Record = {
    "candidates": [            # ALWAYS a list (empty if failed; len 1 for 1-answer; len k_min..k for multi)
        {
            "label": "D",      # normalized to spec["labels"]
            "rank": 1,         # 1-indexed rank (1 = most likely, 2 = next most probable, ...)
            "rationale": "...",
            "extra": {},       # any extra spec["answer"] fields
        },
    ],
    "failed": False,
    "think": None,             # populated ONLY when protocol.needs_think is True
    "label": "D",              # alias for candidates[0]["label"] (None if failed)
    "rationale": "...",        # alias for candidates[0]["rationale"]
    # NOTE: oracle/gold/meta provenance is NEVER included in R0Record!
}
```

Helper utilities on `R0Record` (shared across all plugins):
- `unique_candidates(r0)` → deduplicated `{label: {"rationales": [...], "ranks": [...], "best_rank": int, "count": int}}` (protocols choose explicitly whether to ignore `count` and `ranks`).
- `max_r0_k(r0)` → `max(len(rec["candidates"]) for rec in r0.values())` so protocols gracefully adapt phrasing between `k = 1` and `k >= 2`.

### 3. The `Protocol` Plugin Interface & `RoundCtx`

```python
@dataclass(frozen=True)
class RoundCtx:
    run_id: str
    task: str                        # rendered task text (from item INPUT only — never gold/meta)
    spec: dict                       # benchmark spec
    cfg: dict                        # full resolved experiment config
    fmt: str                         # default benchmark answer_instruction(spec)
    agents: tuple[str, ...]          # ("a1", ..., "aN")
    base_systems: dict[str, str]     # pure Round-0 system prompts (read-only)
    r0: dict[str, dict]              # normalized R0Records
    history: list[dict[str, dict]]   # [raw_r0, rev_round_1, ..., rev_round_{r-1}]
    state: dict                      # protocol's persistent per-run proto_state


class Protocol(ABC):
    type_name: str                   # registry key, e.g. "debate", "courtroom", "evidence_board"
    needs_think: bool = False        # if True, PanelApp requests _think from Runner

    def __init__(self, proto_id: str, params: dict | None = None):
        self.id = proto_id           # unique instance id in this run (e.g. "evidence_board_blind")
        self.params = dict(params or {})

    def validate(self, cfg: dict) -> None: ...
    def n_rounds(self, cfg: dict) -> int: return int(cfg["rounds"])
    def init_state(self, run_id: str, r0: dict[str, dict], cfg: dict) -> dict: return {}
    def subphases(self, r: int, cfg: dict) -> list[str]: return [""]
    @abstractmethod
    def calls(self, ctx: RoundCtx, r: int, subphase: str) -> list[Call]: ...
    def parse(self, call: Call, text: str, ctx: RoundCtx) -> dict | None: ...
    def apply(self, state: dict, r: int, subphase: str, results: dict[str, dict], ctx: RoundCtx) -> dict: return state
    def decide(self, state: dict, history: list[dict], orch: dict | None, ctx: RoundCtx) -> dict | None: return None
    def readout_view(self, state: dict, history: list[dict], ctx: RoundCtx) -> str | None: return None
    def est_extra_tokens(self, n_agents: int, k_r0: int, r: int) -> int: return 150 + (n_agents - 1) * 120
```

### 4. Registry & YAML Config Syntax

Protocols register via `@register("name")` in `steering_agents/panel/protocols/registry.py` (with dynamic import support `"pkg.mod:ClassName"` for external plugins without touching core code!).

YAML `protocols` supports both legacy strings and parameterized plugin blocks:

```yaml
protocols:
  - debate
  - independent
  - type: courtroom
  - id: evidence_board_blind
    type: evidence_board
    max_per_col: 3
    reveal_rank_tags: false
  - id: evidence_board_ranked
    type: evidence_board
    max_per_col: 3
    reveal_rank_tags: true
```

`spec.load_experiment()` resolves this into:
- `cfg["protocol_specs"]`: normalized list of `{"id": ..., "type": ..., "params": {...}}` (checking unique `id`s and validating every protocol via `proto.validate(cfg)`).
- `cfg["protocols"]`: list of protocol `id` strings (`["debate", "independent", "courtroom", "evidence_board_blind", ...]`), keeping `metrics.py`, `analysis.py`, and `panel_report.py` fully compatible!

### 5. Phase Naming, Custom Readouts, & Partial-Run Compatibility

| Phase Name | Meaning | Stored in `records_shard*.jsonl`? |
|---|---|---|
| `initial` | Shared Round 0 (`t = 1`) | Yes (`a1..aN`) |
| `rev:<id>:<subphase>` | Auxiliary protocol step in round `r = t - 1` (e.g., `clerk`, `lab`, `opening`) | Yes (with `info={"protocol": id, "round": r, "subphase": subphase}`) |
| `rev:<id>` | Primary voting output of round `r = t - 1` (`subphase == ""`) | Yes (`a1..aN`) |
| `orch:<id>` | Optional tie-break / chair judge after protocol's final round (`t = 1 + n_rounds`) | Yes (`orchestrator`) |
| `dec:<id>` | Optional deterministic protocol-native decision emitted by `Protocol.decide()` | Yes (`agent="protocol"`, zero LLM calls, via `Runner` synthetic-record hook) |

- **New `protocol` aggregator in `aggregate.py`:** `decide("protocol", answers, spec, orch, proto_dec)` returns `proto_dec["label"]` when a protocol emitted a `dec:<id>` decision (e.g. `independent_audit` rubric score, `ranked_ballot` IRV, `sealed_appeals` 3-of-4 supermajority), falling back cleanly to `vote_then_judge` for voting-only protocols.
- **Variable round counts & sparse voting in `metrics.py`:**
  - `PanelApp.T = 1 + max(p.n_rounds(cfg) for p in active_protocols)`.
  - Each protocol only runs phases for `r <= p.n_rounds(cfg)` and schedules `orch:<id>` / `dec:<id>` at `t == 1 + p.n_rounds(cfg)`.
  - `metrics.organise()` keeps exact partial-run truncation for dense voting protocols (`debate`, `independent`) while also supporting sparse-voting protocols (e.g., `courtroom` where rounds `1..3` have auxiliary subphases and round `4` has the `rev:courtroom` juror vote) and zero-vote protocols (`independent_audit` emitting `dec:independent_audit`).
- **KV-cache auto-sizing in `run_panel.py`:** `--max-num-seqs auto` uses `max(p.est_extra_tokens(n_agents, k_r0, r) for p in app.protocol_objs.values() for r in 1..nr)` instead of hard-coding `"debate" in cfg["protocols"]`.
- **Explicit completion markers (`done:<id>`) & authoritative `protocol` readout:** Any round that finishes without a full `a1..aN` primary ballot (sparse-voting, zero-vote, or legitimately skipped conditional rounds) emits a deterministic `done:<id>` marker so metrics never misclassify valid early exits as killed runs. Protocols that override `decide()` set `has_native_decision = True`, and `aggregate.decide("protocol", ..., expect_native=True)` never silently falls back to `vote_then_judge` if `dec:<id>` is missing or failed.
- **Per-protocol orchestrator policy & call routing:** `Protocol.orchestrator_policy()` supports `"default" | "always" | "never" | "on_tie"`, and `Call.info` supports explicit `model_slot` (`"base"` or `"a1".."aN"`) and `sampling` overrides decoupled from `Call.agent`.
- **Structured inputs & strict R0 isolation:** `RoundCtx` passes deep-copied snapshots with oracle provenance and unauthorized `_think` stripped, plus sanitized `ctx.item_input` so single-option / pairwise protocols can render subsets of choices cleanly.
- **Strict cached Round 0 seeding (`--seed-r0`):** `run_panel.py --seed-r0 <dir_or_jsonl>` validates benchmark/agent/multi-initial compatibility, every primary & secondary label, full shard coverage (unless `--allow-partial-seed-r0`), required `_think` logs, and absence of conflicting destination records, repairing any torn JSONL tail before appending.
- **Implementation status:** All 10 protocols (`courtroom`, `blind_lab`, `corridor_consults`, `dissent_hearing`, `mm_conference`, `ranked_ballot`, `evidence_board`, `independent_audit`, `pairwise_tournament`, `sealed_appeals`) plus `debate` and `independent` are implemented and registered under `steering_agents/panel/protocols/`, with a ready-to-run side-by-side Ranked Top-2 config at `configs/panel/healthcare_10protocols_ranked_top2.yaml` and end-to-end + adversarial tests in `tests/protocols_10_test.py` and `tests/protocol_plugin_test.py`.
