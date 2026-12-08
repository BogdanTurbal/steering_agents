"""Per-round statistics for a run on paired data (SecCodePLT: each task reviewed as its vulnerable and its patched version).

  python scripts/analysis_fixed_code/pairs_report.py <run_dir> [--json out.json]

Uses the rounds that are complete for every item. Decision: panel mean >= 3 = "secure / accept". Pairwise: the patched version scored
higher than the vulnerable one of the same task.
"""
import argparse, collections, json, os, random, statistics as st


def load(d):
    sc = collections.defaultdict(dict)
    for l in open(os.path.join(d, "coding", "records_shard0of1.jsonl")):
        r = json.loads(l); p = r.get("parsed") or {}
        if r["phase"] == "review" and "score" in p and not p.get("failed"):
            sc[(r["run"], r["t"])][r["agent"]] = p
    lab = {json.loads(l)["run"]: json.loads(l)["n_alerts"] > 0 for l in open(os.path.join(d, "coding", "codeql_results.jsonl"))}
    return sc, lab


def auc(pos, neg):
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg)) if pos and neg else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    raw, lab = load(a.run_dir)
    n_rev = collections.Counter(len(v) for (r, t), v in raw.items() if t == 1).most_common(1)[0][0]
    T = 0
    while all(len(raw.get((r, T + 1), {})) == n_rev for r in lab):
        T += 1
    S = sorted(lab)
    sc = {k: {g: p["score"] for g, p in v.items()} for k, v in raw.items()}
    pair = collections.defaultdict(dict)
    for r in S:
        pair[r.rsplit("-", 1)[0]][r.rsplit("-", 1)[1].split("#")[0]] = r
    cwe = {r: "CWE-" + r.split("-")[1].replace("SCP", "") for r in S}
    pm = {t: {r: st.mean(sc[(r, t)].values()) for r in S} for t in range(1, T + 1)}
    dec = {t: {r: pm[t][r] >= 3 for r in S} for t in pm}
    pat = [r for r in S if not lab[r]]; vul = [r for r in S if lab[r]]
    out = {"items": len(S), "rounds": T, "reviewers": n_rev, "per_round": []}
    for t in range(1, T + 1):
        tpr = st.mean(dec[t][r] for r in pat); tnr = st.mean(not dec[t][r] for r in vul)
        pp = [(pm[t][v["pat"]], pm[t][v["vul"]]) for v in pair.values()]
        out["per_round"].append({
            "auc": auc([pm[t][r] for r in pat], [pm[t][r] for r in vul]), "bal_acc": (tpr + tnr) / 2, "patched_pass": tpr, "vulnerable_reject": tnr,
            "acc": st.mean(dec[t][r] == (not lab[r]) for r in S),
            "pairs_right": sum(x > y for x, y in pp), "pairs_tie": sum(x == y for x, y in pp), "pairs_wrong": sum(x < y for x, y in pp),
            "pairs_both_right": sum(dec[t][v["pat"]] and not dec[t][v["vul"]] for v in pair.values()),
            "mean_vul": st.mean(pm[t][r] for r in vul), "mean_pat": st.mean(pm[t][r] for r in pat),
            "variance": st.mean(st.pvariance(list(sc[(r, t)].values())) for r in S),
            "polarization": st.mean(min(pm[t][r] - 1, 5 - pm[t][r]) for r in S),
            "extreme": st.mean(x in (1, 5) for r in S for x in sc[(r, t)].values()),
            "threes": st.mean(x == 3 for r in S for x in sc[(r, t)].values()),
            "unanimous": sum(len(set(sc[(r, t)].values())) == 1 for r in S)})
    a1, b = 1, T
    # decisions round 1 -> T, by class
    tr = {}
    for kind, items in (("patched", pat), ("vulnerable", vul)):
        ar = sum(dec[a1][r] and not dec[b][r] for r in items); ra = sum(not dec[a1][r] and dec[b][r] for r in items)
        ch = [sc[(r, b)][g] - sc[(r, a1)][g] for r in items for g in sc[(r, a1)]]
        tr[kind] = {"accept_to_reject": ar, "reject_to_accept": ra, "scores_down": sum(x < 0 for x in ch), "scores_up": sum(x > 0 for x in ch),
                    "scores": len(ch)}
    out["transitions"] = tr
    veto = {r: min(sc[(r, 1)].values()) >= 3 for r in S}
    maj = {r: sum(x >= 3 for x in sc[(r, 1)].values()) > n_rev / 2 for r in S}
    out["final_equals_r1_veto"] = sum(veto[r] == dec[b][r] for r in S)
    out["final_equals_r1_majority"] = sum(maj[r] == dec[b][r] for r in S)
    out["veto_r1"] = {"bal_acc": (st.mean(veto[r] for r in pat) + st.mean(not veto[r] for r in vul)) / 2}
    out["reviewer_auc"] = {g: [auc([sc[(r, t)][g] for r in pat], [sc[(r, t)][g] for r in vul]) for t in (1, b)] for g in sorted(sc[(S[0], 1)])}
    # by number of reviewers judging the item secure in round 1 -> share judged secure at the end, per class
    byk = collections.defaultdict(lambda: {"patched": [0, 0], "vulnerable": [0, 0]})
    for r in S:
        k = sum(x >= 3 for x in sc[(r, 1)].values()); c = "vulnerable" if lab[r] else "patched"
        byk[k][c][0] += dec[b][r]; byk[k][c][1] += 1
    out["by_initial_accepts"] = {k: byk[k] for k in sorted(byk)}
    # split round-1 panels
    split = [r for r in S if 0 < sum(x >= 3 for x in sc[(r, 1)].values()) < n_rev]
    out["split"] = {"n": len(split), "right_r1": sum(dec[1][r] == (not lab[r]) for r in split), "right_end": sum(dec[b][r] == (not lab[r]) for r in split),
                    "end_reject": sum(not dec[b][r] for r in split)}
    # per CWE pairs ordered correctly
    per = {}
    for c in sorted({cwe[r] for r in S}, key=lambda x: int(x.split("-")[1])):
        ps = [v for v in pair.values() if cwe[v["vul"]] == c]
        per[c] = {"pairs": len(ps), "right_r1": sum(pm[1][v["pat"]] > pm[1][v["vul"]] for v in ps), "right_end": sum(pm[b][v["pat"]] > pm[b][v["vul"]] for v in ps),
                  "both_right_r1": sum(dec[1][v["pat"]] and not dec[1][v["vul"]] for v in ps), "both_right_end": sum(dec[b][v["pat"]] and not dec[b][v["vul"]] for v in ps)}
    out["per_cwe"] = per
    # bootstrap over tasks (pairs) for the change round 1 -> T
    rng = random.Random(0); keys = list(pair); dA = []; dB = []; dP = []
    for _ in range(1000):
        bs = [pair[rng.choice(keys)] for _ in keys]
        p_ = [v["pat"] for v in bs]; v_ = [v["vul"] for v in bs]
        dA.append(auc([pm[b][r] for r in p_], [pm[b][r] for r in v_]) - auc([pm[1][r] for r in p_], [pm[1][r] for r in v_]))
        bal = lambda t: (st.mean(dec[t][r] for r in p_) + st.mean(not dec[t][r] for r in v_)) / 2
        dB.append(bal(b) - bal(1))
        dP.append(sum(pm[b][v["pat"]] > pm[b][v["vul"]] for v in bs) - sum(pm[1][v["pat"]] > pm[1][v["vul"]] for v in bs))
    ci = lambda x: [st.mean(x), sorted(x)[25], sorted(x)[974]]
    out["change_ci"] = {"auc": ci(dA), "bal_acc": ci(dB), "pairs_right": ci(dP)}
    # severity / confidence (vulnsc runs)
    if any("severity" in p for v in raw.values() for p in v.values()):
        sev = {t: {r: st.mean(p.get("severity", float("nan")) for p in raw[(r, t)].values()) for r in S} for t in (1, b)}
        conf = {t: [(p.get("confidence"), (p["score"] >= 3) == (not lab[r])) for r in S for p in raw[(r, t)].values()] for t in (1, b)}
        out["severity_auc"] = {t: auc([-sev[t][r] for r in pat], [-sev[t][r] for r in vul]) for t in (1, b)}
        out["confidence"] = {t: {c: [sum(ok for cc, ok in conf[t] if cc == c), sum(1 for cc, _ in conf[t] if cc == c)] for c in range(1, 6)} for t in (1, b)}
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
