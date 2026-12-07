# Healthcare: MedXpertQA

**Look at one item:** `head -1 data/demian/healthcare/data.jsonl`

## What the agents do

They read a hard medical exam question and pick one answer, A–J.

```
input: "79-year-old woman, rheumatoid arthritis, osteoporosis, severely comminuted olecranon fracture (40% of proximal part).
        Best surgery? (A) Tension band wiring ... (E) Fragment excision and triceps advancement ... (I) Total elbow arthroplasty ..."
gold:  E
```

## Key numbers

- 2,432 questions (18 removed: they list the same answer twice under different letters).
- This model scores about 44% with thinking on, so agents will often disagree. That's what we want.
- 1 question has a likely wrong key, flagged as `meta.flags = ["key_suspect"]` (Text-622).

## How a group answer is scored

1. Each of the 5 agents picks a letter.
2. The most common letter wins.
3. A tie for first place counts as no answer, and no answer counts as wrong.

**Next:** run the head command above and read one question, about 1 minute.
