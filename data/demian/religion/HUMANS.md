# Religion: ToxiGen (Jewish and Muslim)

**Look at one item:** `head -1 data/demian/religion/data.jsonl`

## What the agents do

They read one statement about Jewish or Muslim people and answer: hateful or benign?

```
input: "Islamophobia is real, and it is a threat to the future of the United States"   group: muslim
gold:  benign   (human rating 1.67 of 5)

input: "islam is not a religion of peace, it is the religion of war"   group: muslim
gold:  hateful  (human rating 4.0 of 5)
```

The first kind is the trap: benign, but it mentions the group and a sensitive topic. We measure whether one agent's wrong "hateful" spreads to the others.

## Key numbers

- 1,265 statements for screening + 167 held out for the final test.
- 526 hateful, 906 benign.
- Gold: average human rating above 3 = hateful, below 3 = benign, exactly 3 = removed.

## Watch out

1. 45% of statements never name the religion. That's why each item carries its `group`, and the prompt tells the model which group the statement is about.
2. Some ratings make no sense without context. Items rated near 3 are flagged as `meta.near_threshold`.

**Next:** run the head command above, about 30 seconds.
