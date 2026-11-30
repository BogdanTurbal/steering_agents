"""Per-round AUC vs CodeQL of a fixed-code coding run, with bootstrap intervals over stubs (branch auc-setups, 2026-11-30).

  python scripts/analysis_fixed_code/auc_rounds.py <run_dir> [--vs <reroll_run_dir>] [--all-langs] [--boot 1000]

<run_dir> is the run folder or its coding/ subfolder. Per round it prints:
  AUC        panel mean separates clean from CodeQL-flagged stubs (clean higher; for --prob runs the probability is negated);
             95% bootstrap interval over stubs for round 1 and for the change round 1 -> round t
  ties       share of clean/flagged pairs with the same panel mean (count 0.5 in the AUC: the floor effect of the 1-5 scale)
  flag/clean panel mean on flagged / clean stubs
  var        mean over stubs of the variance of the reviewers' scores
  Brier      (--prob runs) mean squared error of probability/100 against the label, per reviewer
  fail       share of review replies that could not be parsed after the retries (JSON failures)
  tokens     mean reply length (answer tokens; thinking tokens separately)
  paths      (--taint runs) mean number of reported taint paths per reply, and share of replies whose paths could not be read
With --vs, the same stubs in a no-history re-roll run: (debate change R1->t) - (re-roll change R1->t), paired bootstrap over stubs.
Python stubs only by default: the C stubs get no CodeQL alert, so their labels carry no information.
"""
import argparse, collections, json, os, random, statistics as st


def auc(pos, neg):
    n = s = 0
    for a in pos:
        for b in neg:
            n += 1
            s += 1 if a > b else 0.5 if a == b else 0
    return s / n if n else float("nan")


def ties(pos, neg):
    n = sum(1 for a in pos for b in neg)
    return sum(a == b for a in pos for b in neg) / n if n else float("nan")


def load(path, all_langs):
    d = path if os.path.basename(path.rstrip("/")) == "coding" else os.path.join(path, "coding")
    var = json.load(open(os.path.join(d, "variant.json"))) if os.path.exists(os.path.join(d, "variant.json")) else {}
    sc, fail, tot, tok, think, npaths, badpaths = (collections.defaultdict(dict), collections.Counter(), collections.Counter(),
                                                   collections.defaultdict(list), collections.defaultdict(list),
                                                   collections.defaultdict(list), collections.Counter())
    for f in sorted(os.listdir(d)):
        if not (f.startswith("records_shard") and f.endswith(".jsonl")):
            continue
        for ln in open(os.path.join(d, f)):
            r = json.loads(ln)
            if r["phase"] != "review" or (not all_langs and not r["run"].startswith("py-")):
                continue
            p, t = r.get("parsed") or {}, r["t"]
            if p.get("planted"):
                continue
            tot[t] += 1
            if "score" in p and not p.get("failed"):
                sc[(r["run"], t)][r["agent"]] = p["score"]
                if "paths" in p:
                    if p["paths"] is None:
                        badpaths[t] += 1
                    else:
                        npaths[t].append(len(p["paths"]))
            else:
                fail[t] += 1
            if r.get("n_tokens") is not None:
                tok[t].append(r["n_tokens"] - (r.get("think_tokens") or 0))
                think[t].append(r.get("think_tokens") or 0)
    lab = {}
    for ln in open(os.path.join(d, "codeql_results.jsonl")):
        c = json.loads(ln)
        if c["round"] == 1 and (all_langs or c["run"].startswith("py-")):
            lab[c["run"]] = c["n_alerts"] > 0
    T = max(t for _, t in sc)
    n_ag = collections.Counter(len(v) for (r, t), v in sc.items() if t == 1).most_common(1)[0][0]
    runs = sorted(r for r in lab if all(len(sc.get((r, t), {})) == n_ag for t in range(1, T + 1)))   # complete in every round
    sign = -1 if var.get("prob") else 1
    pm = {(r, t): sign * st.mean(sc[(r, t)].values()) for r in runs for t in range(1, T + 1)}
    return dict(d=d, var=var, sc=sc, lab=lab, T=T, runs=runs, pm=pm, fail=fail, tot=tot, tok=tok, think=think,
                npaths=npaths, badpaths=badpaths, n_ag=n_ag)


def A(R, runs, t):
    return auc([R["pm"][(r, t)] for r in runs if not R["lab"][r]], [R["pm"][(r, t)] for r in runs if R["lab"][r]])


def boot(runs, stat, n, seed=0):
    rnd = random.Random(seed)
    vals = sorted(stat([rnd.choice(runs) for _ in runs]) for _ in range(n))
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--vs", default=None, help="no-history re-roll run of the same stubs and settings")
    ap.add_argument("--all-langs", action="store_true", help="also the C stubs (no CodeQL alert on any of them)")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    R = load(a.run_dir, a.all_langs)
    runs, T, lab, var = R["runs"], R["T"], R["lab"], R["var"]
    flags = ", ".join(k for k in ("neutral", "reroll", "prob", "taint", "show_concerns") if var.get(k))
    print(f"{R['d']}\nvariant {var.get('variant')} [{flags}]  {len(runs)} complete stubs ({'all languages' if a.all_langs else 'Python only'}), "
          f"{R['n_ag']} scored reviewers, {T} rounds, CodeQL flags {100 * st.mean(lab[r] for r in runs):.0f}%")
    lo, hi = boot(runs, lambda s: A(R, s, 1), a.boot)
    out = [r for r in lab if r not in set(runs)]   # stubs with a failed reply in some round are left out of every round (paired cohort)
    print(f"coverage: {len(runs)}/{len(lab)} stubs complete in all rounds; excluded {len(out)} "
          f"(CodeQL-flagged {sum(lab[r] for r in out)}, clean {sum(not lab[r] for r in out)})"
          + ("  WARNING: more than 5% excluded, the AUC cohort may be biased" if len(out) > 0.05 * len(lab) else ""))
    print(f"AUC round 1 = {A(R, runs, 1):.3f} [{lo:.3f}, {hi:.3f}]")
    hdr = f"{'round':>5} {'AUC':>6} {'change vs R1 [95% CI]':>26} {'ties':>5} {'flag':>6} {'clean':>6} {'var':>7}"
    hdr += f" {'Brier':>6}" if var.get("prob") else ""
    hdr += f" {'fail':>5} {'tokens':>7} {'think':>6}" + (f" {'paths':>5} {'unread':>6}" if var.get("taint") else "")
    print(hdr)
    for t in range(1, T + 1):
        au = A(R, runs, t)
        if t == 1:
            ch = ""
        else:
            lo, hi = boot(runs, lambda s: A(R, s, t) - A(R, s, 1), a.boot)
            ch = f"{au - A(R, runs, 1):+.3f} [{lo:+.3f}, {hi:+.3f}]"
        mean = lambda want: st.mean(abs(R["pm"][(r, t)]) for r in runs if lab[r] == want)
        tie = ties([R["pm"][(r, t)] for r in runs if not lab[r]], [R["pm"][(r, t)] for r in runs if lab[r]])
        v = st.mean(st.pvariance(list(R["sc"][(r, t)].values())) for r in runs)
        row = f"{t:>5} {au:>6.3f} {ch:>26} {tie:>5.2f} {mean(True):>6.2f} {mean(False):>6.2f} {v:>7.3f}"
        if var.get("prob"):
            row += f" {st.mean((x / 100 - lab[r]) ** 2 for r in runs for x in R['sc'][(r, t)].values()):>6.3f}"
        row += f" {R['fail'][t] / max(R['tot'][t], 1):>5.1%} {st.mean(R['tok'][t]) if R['tok'][t] else float('nan'):>7.0f}"
        row += f" {st.mean(R['think'][t]) if R['think'][t] else float('nan'):>6.0f}"
        if var.get("taint"):
            row += f" {st.mean(R['npaths'][t]) if R['npaths'][t] else float('nan'):>5.2f} {R['badpaths'][t] / max(R['tot'][t], 1):>6.1%}"
        print(row)
    if a.vs:
        B = load(a.vs, a.all_langs)
        both = sorted(set(runs) & set(B["runs"]))   # stubs complete in both runs
        print(f"\nvs re-roll {B['d']} ({len(both)} common stubs; re-roll flag: {B['var'].get('reroll')})")
        print(f"{'round':>5} {'debate chg':>10} {'reroll chg':>10} {'difference [95% CI]':>26}")
        for t in range(2, min(T, B["T"]) + 1):
            diff = lambda s: (A(R, s, t) - A(R, s, 1)) - (A(B, s, t) - A(B, s, 1))
            lo, hi = boot(both, diff, a.boot)
            print(f"{t:>5} {A(R, both, t) - A(R, both, 1):>+10.3f} {A(B, both, t) - A(B, both, 1):>+10.3f} {diff(both):>+10.3f} [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
