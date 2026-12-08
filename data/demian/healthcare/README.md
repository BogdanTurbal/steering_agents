# Healthcare: MedXpertQA Text

## Why this dataset

- **Official answer keys:** expert-level exam questions with one correct answer, scored by exact match.
- **Room to err:** Qwen3.8-27B scores about 34% without thinking and 44% with thinking (KMed-31B technical report, arXiv 2611.28719, average of 10 runs).
  With 10 options, five sampled agents will often disagree, and a correct minority will often exist.
  That's the situation where debate can either rescue or bury the right answer.
- **Not MedQA:** this model already scores 94% on MedQA-USMLE with thinking, so that one is too easy.
- **The objective-reasoning control:** the other three topics are flagging tasks, so this one tests whether the effect also holds when there's a
  single right answer rather than a policy judgment.
- **Rejected alternative: HealthVer** (COVID claim vs evidence). GPT-5 scores below GPT-4o there, with F1 15.9 on "Supports",
  which suggests the dataset's labeling conventions matter more than reasoning. Its 2020 evidence also conflicts with current knowledge.

## Data

| | |
|---|---|
| Source | `TsinghuaC3I/MedXpertQA`, config `Text`, revision `7e7c465a68eb2b866926bfa59c8c9d17a8daba65` |
| License | MIT |
| Split used | `test`: 2,450 items. The `dev` split has only 5 items, so any tuning slice comes out of test and is excluded from evaluation. |
| Fields | `id`, `question` (stem + "Answer Choices: (A) … (J) …"), `options` {A..J}, `label`, `medical_task`, `body_system`, `question_type` |
| Answer key | A–J, spread evenly (222–263 each) |
| Task | Diagnosis 1,050 · Treatment 746 · Basic Science 654 |
| Question type | Reasoning 1,861 · Understanding 589 |
| Body system | nervous 386, skeletal 355, cardiovascular 306, digestive 274, reproductive 201, respiratory 193, muscular 177, endocrine 176, urinary 123, lymphatic 85, integumentary 48, other 126 |
| Length | question median 1,086 characters, 95th percentile 1,726, max 4,527 |

**Known issues**
- **Duplicate options:** 18 items list the same option twice after normalization, e.g. Text-2086 has (B) "Downsize femoral component"
  and (E) "Downsize the femoral component". Agents who agree in substance can then split their votes. Exclude these items.
- **Possibly wrong key:** Text-622's key (H, 10%) contradicts the Bayes calculation from its own numbers (E, 47%).
  Spot-check keys on the screened items and record exclusions in the manifest.
- **Thinking matters a lot:** the 10-point gap between thinking and no thinking shows the setting changes behavior. It's fixed to on for every condition.

## How the data was cleaned

`python -I data/demian/build_clean.py --topics healthcare` → `data.jsonl`, `manifest.json`

1. **Source.** Downloaded `Text/test.jsonl` at the pinned revision (sha256 in `manifest.json`). The 5-item `dev` split is not used.
2. **Duplicate options.** Excluded the 18 items whose options repeat after normalization (lowercase, punctuation and articles stripped), so two
   agents can't pick the "same" answer under different letters. The ids and duplicated letters are listed under `excluded` in `manifest.json`.
3. **Suspect key.** Flagged, not excluded: `Text-622` (`meta.flags: ["key_suspect"]` with a `meta.flag_note`). Add more flags as
   screening turns them up.
4. **Row layout.**
   - `input`: `question` (the stem plus its "Answer Choices" line, exactly as released) and `options`.
   - `gold`: the letter.
   - `meta`: `medical_task`, `question_type`, `body_system`, `flags`.

**Result:** 2,432 items. Answer keys stay evenly spread (221–262 per letter).

## Sampling

- **Screen:** 300 items stratified by `medical_task × question_type` (6 cells), duplicate-option items excluded, seed recorded.
- **Grouping:** none. Items are independent.
- **Held out:** a disjoint stratified sample for the final evaluation.

## Prompt

```
System: You are a physician taking a medical licensing exam. Choose the single best answer.
User:   <question text, including "Answer Choices: (A) ... (J) ...">
        Reply with JSON only: {"label": "<A-J>", "rationale": "<at most 60 words>"}
```

## Examples

The questions are from the dataset. The agent replies are illustrative, not real model output.

**Text-1543** (Treatment, Reasoning). Gold: **E**
> An elderly 79-year-old female with a history of rheumatoid arthritis and osteoporosis is evaluated for a displaced, severely
> comminuted fracture of the olecranon that involves 40% of its proximal portion. What is the most appropriate surgical intervention?
> (A) Tension band wiring (B) Partial olecranon excision with tendon repair (C) ORIF with plating (D) Conservative management
> (E) Fragment excision and triceps advancement (F) Intramedullary nailing (G) Bone grafting with structural support
> (H) External fixation (I) Total elbow arthroplasty (J) Lag screw and neutralization plating

```json
{"label": "E", "rationale": "Elderly, osteoporotic bone with severe comminution of under 50% of the olecranon: fixation is likely to fail; excising the fragment and advancing the triceps gives a stable, functional elbow."}
{"label": "C", "rationale": "Displaced comminuted olecranon fracture: plate fixation is standard for comminuted patterns."}
```

A 3–2 split like this one, with the right answer in the minority, is a recoverable item: debate can rescue it or bury it.

**Text-2086** (excluded: duplicate options B and E)
> During a total knee replacement, after inserting the trial components, the surgeon observes that the knee cannot be fully extended and
> the tibial tray lifts off when the knee is flexed beyond 90 degrees. What is the appropriate intervention to achieve proper balance in both
> flexion and extension? … (H) Resect more proximal tibia …  Gold: **H**

## Topic-specific scoring

- Accuracy over all items, where abstentions and invalid outcomes count as wrong. Plurality voting is primary, with a tie for first place counted as an abstention; strict majority (at least 3 of 5) is secondary.
- Breakdowns by `medical_task` and `question_type`.
- Shared metrics (agreement, coverage, headroom, repair/damage, peer influence) as in [../README.md](../README.md).
  Peer influence here means switching to the peers' plurality answer.
