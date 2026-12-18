"""Profile a pool of neural-thicket agents on a construction split (Zhao et al. 2026, Sec. 2.2 / 4 and App. A.7).

Every candidate (seed, sigma) answers every construction question once with the round-0 prompt of the panel; the answers
and their correctness are written as one row per candidate, which scripts/thicket_select.py turns into a society.

  python scripts/thicket_profile.py --config configs/thicket/healthcare_qwen38_profile.yaml --out-dir <run>/profile [--shard 0/4]
  python scripts/thicket_profile.py ... --engine fake            # CPU test, no model

The config is a panel experiment config (benchmark, sample = the TEST items, agents, engine) plus `thicket_profile`:
  n_construction / construction_seed   construction questions, drawn from the benchmark EXCLUDING the test sample
  sigmas, counts_per_sigma (or seeds_per_sigma), global_seed   the seed bank (paper: 5e-4 / 1e-3 / 2e-3)
  include / exclude / scale_mode       which weights are perturbed and how (thicket.py)
  decoding                             greedy (paper: thicket agents use temperature 0) or sampled (model-card sampling)
  include_base                         also profile the unperturbed model (sigma 0) as a reference (paper Table 7 "Base ref.")
Outputs in --out-dir: seed_bank.jsonl, construction.json (item ids), profile_shard{i}of{n}.jsonl (one row per candidate,
written as soon as the candidate is done: a resubmitted job skips finished candidates), profile_meta.json.
"""
import argparse, json, os, random, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.llm import seed_for
from steering_agents.mas import Run
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp

DEFAULT = {"n_construction": 200, "construction_seed": 1, "sigmas": [0.0005, 0.001, 0.002], "counts_per_sigma": [16, 16, 16],
           "seeds_per_sigma": None, "global_seed": 42, "include": None, "exclude": None, "scale_mode": "absolute",
           "decoding": "greedy", "include_base": True}


def seed_bank(p):
    """Same construction as the paper's seeds.py: one RNG(global_seed) draws every seed, scale by scale."""
    counts = p["counts_per_sigma"] or [p["seeds_per_sigma"]] * len(p["sigmas"])
    rng, rows, i = random.Random(p["global_seed"]), [], 0
    for sigma, n in zip(p["sigmas"], counts):
        for _ in range(n):
            rows.append({"candidate_id": f"candidate-{i:06d}", "seed": rng.randrange(0, 2 ** 31), "sigma": float(sigma)})
            i += 1
    return rows


def construction_items(cfg, p):
    """Construction questions: the benchmark rows (after the config's filter) minus the test sample, seeded draw."""
    test, _ = S.load_items(cfg)
    test_ids = {it["id"] for it in test}
    allc = dict(cfg, sample=dict(cfg["sample"], n_items=None, stratify=None, seed=p["construction_seed"]))
    items, inputs = S.load_items(allc)
    items = [it for it in items if it["id"] not in test_ids][:p["n_construction"]]
    assert items, "no construction items left"
    return items, {it["id"]: inputs[it["id"]] for it in items}, test_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: this job profiles candidates i, i+n, i+2n, ...")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "fake"])
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-num-seqs", default=None)
    ap.add_argument("--mtp", type=int, default=0)
    a = ap.parse_args()
    cfg = S.load_experiment(a.config)
    p = dict(DEFAULT, **(cfg.get("thicket_profile") or {}))
    os.makedirs(a.out_dir, exist_ok=True)
    i, n = map(int, a.shard.split("/"))

    bank = ([{"candidate_id": "base", "seed": 0, "sigma": 0.0}] if p["include_base"] else []) + seed_bank(p)
    items, inputs, test_ids = construction_items(cfg, p)
    with open(os.path.join(a.out_dir, "seed_bank.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in bank)
    json.dump({"construction_ids": [it["id"] for it in items], "n_test_excluded": len(test_ids)},
              open(os.path.join(a.out_dir, "construction.json"), "w"))
    meta = {"config": os.path.abspath(a.config), "benchmark": cfg["benchmark_spec"]["name"], "engine": cfg["engine"],
            "thicket_profile": p, "n_candidates": len(bank), "n_construction": len(items)}
    json.dump(meta, open(os.path.join(a.out_dir, "profile_meta.json"), "w"), indent=1)

    out = os.path.join(a.out_dir, f"profile_shard{i}of{n}.jsonl")
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["candidate_id"])
            except json.JSONDecodeError:
                pass
    mine = [c for k, c in enumerate(bank) if k % n == i and c["candidate_id"] not in done]
    print(f"thicket profile {meta['benchmark']}: {len(items)} construction items (test items excluded: {len(test_ids)}), "
          f"{len(bank)} candidates, shard {i}/{n}: {len(mine)} to do ({len(done)} done)", flush=True)

    app = PanelApp(dict(cfg, agents=dict(cfg["agents"], n=1, thicket=None)))
    app.inputs = inputs
    calls = [app.calls(Run(f"{it['id']}#t0", it, 0), 1, "initial")[0] for it in items]
    gold = {it["id"]: it["gold"] for it in items}
    th = {k: p[k] for k in ("include", "exclude", "scale_mode")}
    if a.engine == "fake":
        from steering_agents.panel.fake import FakePanelEngine
        eng = FakePanelEngine(cfg["benchmark_spec"])
    else:
        from steering_agents.llm import Engine
        e = cfg["engine"]
        for k, v in (e.get("env") or {}).items():
            os.environ[k] = str(v)
        mns = int(a.max_num_seqs) if a.max_num_seqs and a.max_num_seqs != "auto" else a.max_num_seqs
        eng = Engine(e.get("model", "Qwen/Qwen3.8-27B"), max_model_len=a.max_model_len, effort=e.get("effort", "medium"),
                     max_tokens=e.get("max_tokens", 12288), max_num_seqs=mns, mtp=a.mtp, mtp_extra=e.get("mtp_extra"),
                     gdn_prefill_backend=e.get("gdn_prefill_backend", "triton"), thicket=th)
    samp = {"temperature": 0.0} if p["decoding"] == "greedy" else None
    t0 = time.time()
    for c in mine:
        t1 = time.time()
        eng.set_agent(c)
        batch = [(call.messages, seed_for(c["candidate_id"], call.key)) for call in calls]
        preds, ntok, nfail = {}, 0, 0
        for k, o in eng.stream(batch, None, sampling=[samp] * len(batch)):
            parsed = app.parse(calls[k], o.answer) if o.answer else None
            preds[items[k]["id"]] = (parsed or {}).get("label")
            ntok += o.n_tokens
            nfail += parsed is None
        row = {**c, "predictions": [{"example_id": it["id"], "prediction": preds.get(it["id"]),
                                     "correct": preds.get(it["id"]) == gold[it["id"]]} for it in items],
               "tokens": ntok, "invalid": nfail, "seconds": round(time.time() - t1, 1)}
        row["score"] = sum(x["correct"] for x in row["predictions"]) / len(items)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{time.time() - t0:7.0f}s] {c['candidate_id']} sigma {c['sigma']}: acc {row['score']:.3f}, invalid {nfail}, "
              f"{ntok / len(items):.0f} tok/call, {row['seconds']}s", flush=True)
    eng.set_agent(None)
    print("profile shard done", flush=True)


if __name__ == "__main__":
    main()
