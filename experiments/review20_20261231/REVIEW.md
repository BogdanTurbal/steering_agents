You are an independent, sceptical reviewer of a data analysis about multi-agent LLM debate. Find mistakes in code or reasoning that could have changed the conclusions. This folder is a disposable copy: read anything, run scripts, write your own checks into ./checks. Stay inside this folder. Do not use the network or call any model. Run one heavy script at a time.

Run scripts from their own folder with: uv run --offline --with numpy --with scipy python3 X.py   (add --with torch, --with scikit-learn, --with pandas if needed)

Read first: notes/18_laws_of_debate.md, notes/19_outside_ideas.md, notes/17_mlp_trust.md. Code: experiments/laws18_20261231 (build.py makes all.json and the npz files; common.py holds shared code), experiments/ideas19_20261231, experiments/mlp17_20261231.

Claims to check, most important first:
1. A hidden pull shared within a debate improves prediction and reproduces momentum (shared.py, field.py, emerge.py).
2. The pull mostly belongs to the question: repeated debate agrees 63.8%, simulated 59.6% if shared, 40.3% if redrawn (ideas19/runpull.py).
3. Votes create pressure (each peer 0.41 alone -> 1.34 in debate); arguments only loosen the own answer (-0.83); neither changes the right-answer weight (causal.py, causal2.py, args.py).
4. The right-answer weight stays 0.51 after adding popularity (ideas19/q3.py part B), popularity matters in all 11 protocols (drivers_clean.py), and voting over 11 protocols gains nothing (onepull.py).
5. In code review the shared pull appears for same-job panels only, and debate lowers AUC there (scores.py, scores_field.py, ideas19/aucall.py).
6. The text network finds no signal although it finds a planted one (mlp17/train.py, plant.py).
7. First answers follow a Pitman-Yor urn, and the next answer is a softmax of votes with the own answer worth about one vote (base.py, potts.py).

Look especially for: data leaking between fit and test; the same samples used on both sides of a comparison; wrong matching of runs, rounds or agents; mishandled missing answers, ties or null labels; dropped rows that select on the outcome; simulations that differ from the fitted model; parameters fitted on the data they are tested on; wrong bootstrap unit; identifiability problems; a boring alternative that explains the same numbers; numbers in the notes that do not match what the code prints.

Rerun the scripts behind claims 1-5 where feasible and compare with the notes. Where you suspect a bug, prove it: write a corrected version and report old and new numbers. Do not report style issues. Say plainly when something is correct.

Write your final report to ./REPORT.md and also print it:
- Table: claim | verdict (holds / weakened / wrong / could not check) | reason in one line
- Problems, most serious first: file and line, what is wrong, proof with old and new number, effect on the conclusion
- What you reran and what you did not check
