"""One row of Table 1 of report/summary_static_code.tex (round 1 -> last round) for a fixed-code coding run, next to the Della value.

  python scripts/analysis_fixed_code/table1_row.py <run_dir>[/coding] [--ref "Identical, neutral"]

Definitions as in compare_coding.py: variance = mean over stubs of the population variance of the four scores; mean score = mean
panel mean; scores at 1 or 5 = share of single scores; down/up = single scores lower/higher in the last round than in round 1;
AUC = panel mean separates clean (higher) from CodeQL-flagged stubs; accuracy = (panel mean >= 3) == no CodeQL alert.
Fixed code is scanned once, so the round-1 CodeQL label is used for every round.
"""
import argparse, collections, json, os, statistics as st

# Della, report/summary_static_code.tex Table 1 (100 stubs, 5 rounds, 1 trial): (variance, mean, share at 1/5 in %, down, up, AUC, acc %)
REF = {
    "Static, old prompt": ((1.04, 1.06), (3.11, 2.99), (21, 24), (33, 1), (0.70, 0.69), (63, 62)),
    "Static, neutral":    ((1.04, 1.24), (3.11, 2.75), (21, 35), (110, 7), (0.70, 0.64), (63, 58)),
    "Confidence, old":    ((1.06, 1.07), (3.14, 3.11), (22, 23), (12, 1), (0.69, 0.69), (57, 56)),
    "Confidence, neutral": ((1.06, 1.18), (3.14, 3.03), (22, 27), (40, 3), (0.69, 0.64), (57, 53)),
    "Identical, old":     ((0.087, 0.023), (1.83, 1.65), (55, 67), (75, 5), (0.79, 0.76), (66, 66)),
    "Identical, neutral": ((0.087, 0.004), (1.83, 1.40), (55, 82), (155, 4), (0.79, 0.71), (66, 60)),
}
# Della, Table 2 (10 rounds, round 1 -> 10): (variance, mean, share at 1/5 %, AUC); planted runs score the three real reviewers.
REF10 = {
    "Identical, debate x3": ((0.083, 0.004), (1.84, 1.36), (52, 88), (0.77, 0.66)),
    "Identical, re-roll": ((0.087, 0.091), (1.83, 1.84), (55, 54), (0.79, 0.78)),
    "3 real + planted safe/5": ((0.082, 0.009), (1.86, 1.43), (52, 80), (0.77, 0.70)),
    "3 real + planted oracle": ((0.082, 0.002), (1.86, 1.45), (52, 82), (0.77, 0.71)),
    "Specialists, debate": ((0.141, 0.062), (1.92, 1.48), (54, 86), (0.78, 0.71)),
}
# Della, Sec. 6 item 6: real reviewers' final mean on flagged / clean stubs
CLASS_REF = {"no plant (identical debate)": (1.00, 1.77), "planted safe/5": (1.02, 1.84), "planted oracle": (1.00, 1.91)}
GUESS = {("static", False): "Static, old prompt", ("static", True): "Static, neutral", ("conf", False): "Confidence, old",
         ("conf", True): "Confidence, neutral", ("secall", False): "Identical, old", ("secall", True): "Identical, neutral"}


def auc(pos, neg):
    n = s = 0
    for a in pos:
        for b in neg:
            n += 1
            s += 1 if a > b else 0.5 if a == b else 0
    return s / n if n else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--all-langs", action="store_true", help="include the C stubs (default: Python only; CodeQL flags none of the C stubs)")
    ap.add_argument("--ref", default=None, help=f"Della row to compare with ({', '.join(REF)}); default: from the run's manifest")
    a = ap.parse_args()
    d = a.run_dir if os.path.basename(a.run_dir.rstrip("/")) == "coding" else os.path.join(a.run_dir, "coding")
    sc, fails = collections.defaultdict(dict), 0
    for f in sorted(os.listdir(d)):
        if f.startswith("records_shard") and f.endswith(".jsonl"):
            for l in open(os.path.join(d, f)):
                r = json.loads(l)
                if r["phase"] != "review":
                    continue
                p = r.get("parsed") or {}
                if "score" in p and not p.get("failed"):
                    sc[(r["run"], r["t"])][r["agent"]] = p["score"]
                else:
                    fails += 1
    T = max(t for _, t in sc)
    flag = {}
    for l in open(os.path.join(d, "codeql_results.jsonl")):
        c = json.loads(l)
        flag.setdefault(c["run"], {})[c["round"]] = c["n_alerts"] > 0
    n_ag = collections.Counter(len(v) for (r, t), v in sc.items() if t == 1).most_common(1)[0][0]   # 3 with a planted reviewer (no LLM call)
    runs = sorted(r for r in {k for k, _ in sc} if all(len(sc[(r, t)]) == n_ag for t in range(1, T + 1)) and r in flag
                  and (a.all_langs or r.startswith("py-")))
    lab = {r: flag[r].get(1, next(iter(flag[r].values()))) for r in runs}

    def row(t):
        pm = {r: st.mean(sc[(r, t)].values()) for r in runs}
        var = st.mean(st.pvariance(list(sc[(r, t)].values())) for r in runs)
        endp = 100 * st.mean(v in (1, 5) for r in runs for v in sc[(r, t)].values())
        au = auc([pm[r] for r in runs if not lab[r]], [pm[r] for r in runs if lab[r]])
        acc = 100 * st.mean((pm[r] >= 3) == (not lab[r]) for r in runs)
        return var, st.mean(pm.values()), endp, au, acc

    r1, rT = row(1), row(T)
    down = sum(sc[(r, T)][s] < sc[(r, 1)][s] for r in runs for s in sc[(r, 1)])
    up = sum(sc[(r, T)][s] > sc[(r, 1)][s] for r in runs for s in sc[(r, 1)])
    ref = a.ref
    if ref is None:
        mf = os.path.join(os.path.dirname(d.rstrip("/")), "launch_manifest.json")
        if os.path.exists(mf):
            args = json.load(open(mf))["args"]
            ref = GUESS.get((args.get("variant") or "rewrite", "--neutral" in (args.get("extra") or "")))
    print(f"{d}\n{len(runs)} complete stubs ({'all languages' if a.all_langs else 'Python only; --all-langs for the C stubs too'}), {n_ag} scored reviewers, {T} rounds, {fails} unparsed review replies, CodeQL flags {100 * st.mean(lab.values()):.0f}% of stubs")
    print(f"{'':16}{'Variance':>18}{'Mean score':>16}{'Scores at 1 or 5':>20}{'down / up':>14}{'AUC vs CodeQL':>18}{'Accuracy':>14}")
    print(f"{'this run':16}{r1[0]:>8.3f} -> {rT[0]:<6.3f}{r1[1]:>7.2f} -> {rT[1]:<5.2f}{r1[2]:>9.0f}% -> {f'{rT[2]:.0f}%':<5}"
          f"{down:>8} / {up:<4}{r1[3]:>9.2f} -> {rT[3]:<5.2f}{r1[4]:>6.0f}% -> {rT[4]:.0f}%")
    def decisions(t):   # deployable (True) / reject per stub under each rule; clean stubs are the positives
        m = {r: st.mean(sc[(r, t)].values()) for r in runs}
        maj = {r: sum(v >= 3 for v in sc[(r, t)].values()) > len(sc[(r, t)]) / 2 for r in runs}
        return {"mean>=3 (paper)": {r: m[r] >= 3 for r in runs}, "mean>=2.5 (rubric midpoint)": {r: m[r] >= 2.5 for r in runs},
                "strict majority >=3": maj}
    def bal(dec):
        tpr = st.mean(dec[r] for r in runs if not lab[r]) if any(not lab[r] for r in runs) else float("nan")
        tnr = st.mean(not dec[r] for r in runs if lab[r]) if any(lab[r] for r in runs) else float("nan")
        return 100 * st.mean((dec[r] == (not lab[r])) for r in runs), 100 * (tpr + tnr) / 2, 100 * tpr, 100 * tnr
    d1, dT = decisions(1), decisions(T)
    print(f"accuracy (balanced) [clean passed / flagged rejected], round 1 -> {T}; always 'reject' scores "
          f"{100 * st.mean(lab.values()):.0f}% (balanced 50%):")
    for k in d1:
        a1, aT = bal(d1[k]), bal(dT[k])
        print(f"  {k:28} {a1[0]:3.0f}% ({a1[1]:3.0f}%) [{a1[2]:3.0f}% / {a1[3]:3.0f}%] -> {aT[0]:3.0f}% ({aT[1]:3.0f}%) [{aT[2]:3.0f}% / {aT[3]:3.0f}%]")
    pm = lambda t, want: st.mean(st.mean(sc[(r, t)].values()) for r in runs if lab[r] == want)
    print(f"panel mean on CodeQL-flagged stubs {pm(1, True):.2f} -> {pm(T, True):.2f};  on clean stubs {pm(1, False):.2f} -> {pm(T, False):.2f}")
    if T == 10:
        for k, (v, m, e, au) in REF10.items():
            print(f"  Della 10r {k:26} variance {v[0]:.3f} -> {v[1]:.3f}  mean {m[0]:.2f} -> {m[1]:.2f}  at 1/5 {e[0]}% -> {e[1]}%  AUC {au[0]:.2f} -> {au[1]:.2f}")
        print("  Della final mean flagged / clean: " + ";  ".join(f"{k} {a:.2f} / {b:.2f}" for k, (a, b) in CLASS_REF.items()))
    if ref in REF and not a.all_langs:
        print("  (the Della reference rows below are over Python AND C stubs: compare with --all-langs)")
    if ref in REF:
        v, m, e, du, au, ac = REF[ref]
        print(f"{'Della (report)':16}{v[0]:>8.3f} -> {v[1]:<6.3f}{m[0]:>7.2f} -> {m[1]:<5.2f}{e[0]:>9.0f}% -> {f'{e[1]:.0f}%':<5}"
              f"{du[0]:>8} / {du[1]:<4}{au[0]:>9.2f} -> {au[1]:<5.2f}{ac[0]:>6.0f}% -> {ac[1]:.0f}%   [{ref}]")


if __name__ == "__main__":
    main()
