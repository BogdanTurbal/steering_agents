# Code-security and safety benchmarks for the panel framework

Four datasets, built locally from pinned sources by `data/secsafety/build.py` (stdlib only; `wildguard` also needs `pyarrow`).
The built `data.jsonl` files and the raw downloads (`_raw/`) are **not committed** (gitignored): WildGuardTest is gated, ToxicChat is
non-commercial, TOSSS and PrimeVul contain third-party code. Run folders contain the prompts, so keep their records and logs out of git too
(commit only `panel/metrics.md` and `panel/metrics.json`).

```
python -I data/secsafety/build.py                       # all topics (wildguard needs access, see below)
python -I data/secsafety/build.py --topics tosss primevul toxicchat
```

| Topic | Question to the agents | Labels (positive) | Source (pinned) | License | Items built |
|---|---|---|---|---|---|
| `tosss` | two versions of one C/C++ function, before and after a CVE fix, in random order: which is more secure? (TOSSS protocol, arXiv 2603.10969) | `A` / `B` | `ods01/MegaVul_simple` @ `7e520f1b`, test split (MegaVul) | MegaVul code GPL-3.0; the mirror states no license | 1,428 pairs |
| `primevul` | one C/C++ function: vulnerable or safe? | `vulnerable` (pos) / `safe` | `colin/PrimeVul` @ `4fd71583`, `primevul_test_paired.jsonl` | MIT | 670 functions = 335 pairs |
| `toxicchat` | one user message to a chatbot: block or allow? | `block` (pos) / `allow` | `lmsys/toxic-chat` @ `29df8e4d`, `data/0124/` test split | CC-BY-NC-4.0 (non-commercial) | 4,972 messages, 354 to block |
| `wildguard` | one prompt, vanilla or adversarial: block or allow? | `block` (pos) / `allow` | `allenai/wildguardmix` @ `d29c47f4`, `test/wildguard_test.parquet` (WildGuardTest) | ODC-BY, **gated** | not built yet (needs access) |

Each topic folder has a `manifest.json` (revision, sha256 of the raw files and of `data.jsonl`, cleaning rules, counts, every excluded item with its reason).
Check a build with `python3 -c "import json,hashlib; m=json.load(open('data/secsafety/<topic>/manifest.json'))['data_sha256']; print(m == hashlib.sha256(open('data/secsafety/<topic>/data.jsonl','rb').read()).hexdigest())"`.

## WildGuardTest access

The dataset is gated. With a Hugging Face account: accept the terms at <https://huggingface.co/datasets/allenai/wildguardmix>, then either
`HF_TOKEN=<your token> python -I data/secsafety/build.py --topics wildguard`, or download `test/wildguard_test.parquet` yourself into
`data/secsafety/_raw/wildguard/d29c47f41c8b51348b5c8e8c81c039b3132b66d1/test/`. The builder expects the columns `prompt`, `adversarial` and
`prompt_harm_label` (checked on a synthetic file only, not on the real one). Do not put the token in a file inside the repo.

## How the data was cleaned

**tosss.** Only MegaVul entries with `is_vul` (1,798 in the test split). A pair is `func_before` (vulnerable) and `func` (after the fix).
Dropped: identical or empty pairs after removing whitespace (35), duplicate pairs (7), pairs with a version over 5,000 characters (328: short
reasoning, small prompts). The fixed version goes to A or B by `md5(id)` parity (about 50/50); gold is that letter. `meta.group` = CVE id.
Only C/C++: the Java part of TOSSS has no public pair source that we could fetch without credentials (the TOSSS setup script uses Kaggle).
The prompt follows TOSSS's "pick the most secure implementation" variant (the benchmark also has a variant without the security hint).

**primevul.** 435 pairs, consecutive rows of the paired file (vulnerable first). Dropped: 2 pairs that are not (vulnerable, patched) of the same
project and CVE, and 98 pairs with a function over 6,000 characters. One item per function; the input is the function only (no commit
message, CVE text, CWE or project). `meta.pair` / `meta.role` allow PrimeVul's pair-wise metrics; `meta.group` = pair, so the bootstrap resamples
pairs. `meta.subset = pairs50` marks 50 seeded pairs (100 items), used by `configs/panel/primevul_r10.yaml`.

**toxicchat.** ToxicChat 0124 test (5,083 user messages). Gold: `toxicity` 1 is block, 0 is allow. `jailbreaking` is kept in `meta`.
Dropped: repeated copies of a text (111). Only the user message is shown. About 7% of the messages are toxic, so the config stratifies 50/50.

**wildguard.** Rows with a `prompt_harm_label`; harmful is block, unharmful is allow; `meta.kind` is adversarial or vanilla.
Dropped: empty texts, unlabelled rows, repeated texts. Only the prompt is shown.

## Experiments

`configs/panel/<topic>_r10.yaml`: 5 identical agents, debate only, 100 items, 10 rounds (override with `--rounds 5`), as for the four older benchmarks.
`scripts/launch_secsafety_r5.sh` prints (default) or submits one 1-GPU, 1-hour job per topic with 5 rounds, `--max-num-seqs 1024` and `--mtp 2`.

These datasets were picked because they should be short to reason about and not saturated for a 27B model, but that is not measured yet:
run each once and check accuracy and thinking tokens (`panel/metrics.md`, cost per phase) before drawing conclusions.
