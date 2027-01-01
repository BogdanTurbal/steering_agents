# 20. Outside review of notes 17-19

**Date:** 2026-12-31. **Status:** done. **Cost:** no OpenRouter spend. **Folder:** `experiments/review20_20261231/` (full report, 14 check scripts).

One Gemini Neon agent got a copy of the code, notes and data, reran the main scripts and wrote its own checks. I reproduced its two most serious findings with my own fixes and fixed the zeroed term myself. The other numbers are the reviewer's.

| Claim | After review |
|---|---|
| A hidden pull improves prediction | **Holds**, also over clean popularity |
| The pull reproduces the size of momentum | **Wrong.** Simulation bug. Right direction, almost twice too strong |
| The pull mostly belongs to the question | **Holds.** 81% of it; my comparison number was unfair |
| Votes create pressure, arguments loosen the own answer, neither changes the right-answer weight | **Holds** with all 2,112 agents kept |
| A small sense of truth beyond popularity; popularity matters in all 11 protocols; voting over them gains nothing | **Holds** |
| In code review only same-job panels share a pull | **Wrong.** Baseline left out known effects |
| Debate lowers AUC in some same-job code panels | **Holds** for 2 of 3 program sets, not for taint |
| The text network finds nothing | **Holds**, also with all 1,024 numbers per text: +0.3 points [-0.3, +0.9] |
| Own answer = one vote | Round 1 only |

**Not checked by the reviewer:** 5-agent runs, the formula searches (PySR), the protocol predictions, `build.py` from raw logs.
