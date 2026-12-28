"""Select a society of K thicket agents from a profile (steering_agents/panel/thicket_select.py) and print a summary.

  python scripts/thicket_select.py --profile <run>/profile --method ac_greedy --k 4 --out society_ac_greedy.json
  python scripts/thicket_select.py --profile <run>/profile --summary         # pool accuracy vs the base model, by sigma
"""
import argparse, json, os, statistics as st, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.panel.thicket_select import load_profiles, select


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, help="profile directory (all shards) or one .jsonl")
    ap.add_argument("--method", default="ac_greedy", choices=["ac_greedy", "sc_greedy", "top_accuracy", "random"])
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    rows = load_profiles(a.profile, include_base=True)
    isb = lambda r: r.get("is_base", float(r["sigma"]) == 0)
    base = [r for r in rows if isb(r)]
    pool = [r for r in rows if not isb(r)]
    grp = "prompt_level" if "prompt_level" in pool[0] else "sigma"   # prompt thicket: group by level
    if a.summary or not a.out:
        print(f"pool: {len(pool)} candidates on {len(pool[0]['predictions'])} construction items")
        if base:
            print(f"base model (sigma 0): acc {base[0]['score']:.3f}")
        for s in sorted({float(r[grp]) for r in pool}):
            sc = [r["score"] for r in pool if float(r[grp]) == s]
            above = sum(x > base[0]["score"] for x in sc) if base else "-"
            print(f"  {grp} {s:g}: {len(sc)} candidates, mean {st.mean(sc):.3f}, best {max(sc):.3f}, above base {above}/{len(sc)}")
        for m in ("top_accuracy", "ac_greedy", "sc_greedy"):
            if a.k <= len(pool):
                s = select(pool, m, a.k, a.seed)
                print(f"  {m:13s} K={a.k}: construction proposal hit {s['construction_proposal_hit']:.3f}, "
                      f"member acc {[round(x['construction_score'], 3) for x in s['members']]}")
    if a.out:
        s = select(pool, a.method, a.k, a.seed)
        json.dump(s, open(a.out, "w"), indent=1)
        print(f"wrote {a.out}: {a.method} K={a.k}, proposal hit {s['construction_proposal_hit']:.3f}")


if __name__ == "__main__":
    main()
