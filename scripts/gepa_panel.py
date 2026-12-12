"""GEPA prompt optimization of the multi-agent panel (method: steering_agents/panel/gepa_opt.py, guide: docs/gepa_handover.md).

  # check the OpenAI key and the reflection / judge models (two tiny calls)
  python scripts/gepa_panel.py --config configs/gepa/healthcare.yaml --check-lms
  # real run on the cluster GPU (Qwen in-process; reflection and judge on the OpenAI API)
  python scripts/gepa_panel.py --config configs/gepa/healthcare.yaml --workdir experiments/gepa_healthcare
  # dry run without a GPU: an OpenAI model stands in for Qwen as the task model
  python scripts/gepa_panel.py --config configs/gepa/healthcare_micro.yaml --workdir /tmp/gepa_dry --engine openai
  # CPU test, no model and no key at all
  python scripts/gepa_panel.py --config configs/gepa/healthcare_micro.yaml --workdir /tmp/gepa_fake --engine fake --fake-lms

Writes into --workdir: split.json, candidates.jsonl (every evaluated candidate: text, gate, per-item scores), evals/<hash>/
(model replies, reused on restart), gepa_<stage>/ (GEPA's own state, resumable), stage_<stage>.json, the test configs
<arm>_config.yaml (single_bare, single_tuned, mas_prev_bare, mas_prev_tuned, mas_tuned; see the end of main()), summary.md.
Re-running the same command resumes. The OpenAI key is read from $OPENAI_API_KEY.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import yaml

from steering_agents.panel import gepa_opt as G
from steering_agents.panel import spec as S


def make_engine(a, base_cfg):
    if a.engine == "fake":
        from steering_agents.panel.fake import FakePanelEngine
        return FakePanelEngine(base_cfg["benchmark_spec"], conform=0.6, invalid=0.0)
    if a.engine == "openai":
        from steering_agents.llm_openai import OpenAIEngine
        return OpenAIEngine(a.task_model, reasoning_effort=a.task_effort, max_tokens=a.task_max_tokens, concurrency=a.concurrency)
    from steering_agents.llm import Engine
    e = base_cfg["engine"]
    return Engine(e.get("model", "Qwen/Qwen3.8-27B"), effort=e.get("effort", "medium"), max_tokens=e.get("max_tokens", 12288),
                  max_model_len=a.max_model_len, max_num_seqs=int(a.max_num_seqs) if a.max_num_seqs else None, mtp=a.mtp)


def run_sig(a, base_cfg):
    """The task model and its settings: part of every cache key (gepa_opt.PanelAdapter)."""
    if a.engine == "openai":
        return f"openai|{a.task_model}|{a.task_effort}|{a.task_max_tokens}"
    if a.engine == "fake":
        return "fake"
    e = base_cfg["engine"]
    return f"vllm|{e.get('model')}|{e.get('effort')}|{e.get('max_tokens')}"


def fake_lms():
    """CPU-test stand-ins: the reflection model appends a sentence (keeping the placeholders); the judge gives 5."""
    import re

    def reflect(prompt):
        cur = re.search(r"Current instruction:\n```\n(.*?)\n```", prompt, re.S).group(1)
        return f"```\n{cur}\nCheck your reasoning step by step before answering.\n```"

    def judge(prompt):
        return '{"score": 5, "reason": "fake judge"}'
    for f in (reflect, judge):
        f.usage, f.model, f.effort = {"calls": 0, "input_tokens": 0, "output_tokens": 0}, "fake", None
    return reflect, judge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="GEPA config (configs/gepa/*.yaml)")
    ap.add_argument("--workdir", default=None, help="output folder (default: experiments/gepa_<config name>)")
    ap.add_argument("--engine", default="vllm", choices=["vllm", "openai", "fake"], help="task model: Qwen in-process (vllm), "
                    "an OpenAI model standing in for Qwen (openai, dry run), or a fake (CPU test)")
    ap.add_argument("--task-model", default="gpt-6-luna", help="--engine openai: the stand-in task model")
    ap.add_argument("--task-effort", default="low", help="--engine openai: reasoning_effort of the stand-in task model")
    ap.add_argument("--task-max-tokens", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=32, help="--engine openai: requests in flight")
    ap.add_argument("--fake-lms", action="store_true", help="fake reflection and judge models (CPU test, no key)")
    ap.add_argument("--check-lms", action="store_true", help="only check the reflection and judge models, then exit")
    ap.add_argument("--split-only", action="store_true", help="only build and print the tuning split (checks the data), then exit")
    ap.add_argument("--stages", default=None, help="comma list of stage names to run (default: all in the config)")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-num-seqs", default=None)
    ap.add_argument("--mtp", type=int, default=0)
    a = ap.parse_args()

    gc = yaml.safe_load(open(a.config))
    name = os.path.splitext(os.path.basename(a.config))[0]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    base_path = os.path.join(root, gc["panel_config"]) if not os.path.isabs(gc["panel_config"]) else gc["panel_config"]
    base_cfg = S.load_experiment(base_path)
    spec = base_cfg["benchmark_spec"]

    if a.split_only:
        T = gc["tuning"]
        n_tr = T.get("pool", 3 * T["train"]) if T.get("contested") else T["train"]   # contested: the pool to screen
        train, val, rows = G.tuning_split(base_cfg, n_tr, T["val"], T.get("seed", 1), T.get("filter"),
                                          min_train=T["train"] if T.get("contested") else None)
        gold = lambda ids: dict(sorted(__import__("collections").Counter(rows[i]["gold"] for i in ids).items()))
        print(f"{spec['name']}: {len(rows)} rows; test sample {base_cfg['sample']['n_items']} items; tuning train {len(train)} "
              f"{gold(train)}{' (pool to screen for contested items)' if T.get('contested') else ''}, val {len(val)} {gold(val)}")
        return
    if a.fake_lms:
        reflect, judge = fake_lms()
    else:
        from steering_agents.llm_openai import text_lm
        L = gc["lms"]
        reflect = text_lm(L["reflection"]["model"], L["reflection"].get("reasoning_effort"))
        judge = text_lm(L["judge"]["model"], L["judge"].get("reasoning_effort"))
    if a.check_lms:
        for nm, lm in (("reflection", reflect), ("judge", judge)):
            t0 = time.time()
            out = lm('Reply with JSON only: {"ok": true}')
            print(f"{nm} ({lm.model}): {out.strip()[:80]!r} in {time.time() - t0:.1f}s")
        return

    wd = os.path.abspath(a.workdir or os.path.join(root, "experiments", f"gepa_{name}"))
    os.makedirs(wd, exist_ok=True)
    T = gc["tuning"]
    contested = T.get("contested", False)
    pool_n = T.get("pool", 3 * T["train"]) if contested else T["train"]
    train, val, rows = G.tuning_split(base_cfg, pool_n, T["val"], T.get("seed", 1), T.get("filter"),
                                      min_train=T["train"] if contested else None)   # contested: the pool may be smaller
    print(f"{spec['name']}: tuning items {'pool ' if contested else 'train '}{len(train)} / val {len(val)} (outside the "
          f"{base_cfg['sample']['n_items']}-item test sample); workdir {wd}", flush=True)

    engine = make_engine(a, base_cfg)
    from gepa import optimize
    from gepa.utils.stop_condition import MaxCandidateProposalsStopper

    texts = {"system": gc["seed"]["system"].strip(), "revise": gc["seed"]["revise"].strip()}
    seed_texts = dict(texts)
    stages = gc["stages"] if not a.stages else [s for s in gc["stages"] if s["name"] in a.stages.split(",")]
    score_mode = gc.get("score", "share")
    sig = run_sig(a, base_cfg)

    def make_adapter(st, fixed):
        return G.PanelAdapter(base_path, st["component"], st["rounds"], fixed, seed_texts, engine, rows,
                              os.path.join(wd, f"work_{st['name']}"), judge, gc["task_description"],
                              n_agents=st.get("agents", gc.get("agents", 5)), gate=gc.get("gate"),
                              log=lambda m: print(m, flush=True), run_sig=sig, score_mode=score_mode, val_ids=val)

    screen = None
    if contested:   # keep training items the seed prompt sometimes gets right and sometimes wrong (validation unfiltered)
        st0 = next(st for st in gc["stages"] if st["component"] == "system")
        if st0.get("agents", gc.get("agents", 5)) < 2 or score_mode != "share":
            raise SystemExit("tuning.contested needs score: share and at least 2 answers per item in the system stage (agents)")
        print(f"screening {len(train)} pool items with the seed prompt ({st0.get('agents')} answers each)", flush=True)
        share, cont = G.screen_contested(make_adapter(st0, {"revise": texts["revise"]}), train, {"system": texts["system"]})
        n_all_right = sum(v == 1 for v in share.values())
        n_all_wrong = sum(v == 0 for v in share.values())
        if len(cont) < gc["minibatch"]:
            raise SystemExit(f"only {len(cont)} contested items in a pool of {len(train)}; raise tuning.pool or turn contested off")
        screen = {"pool": len(train), "contested": len(cont), "always_right": n_all_right, "always_wrong": n_all_wrong}
        train = cont[:T["train"]]
        print(f"screen: {screen}; training on {len(train)} contested items", flush=True)
    json.dump({"train": train, "val": val, "screen": screen, "config": os.path.abspath(a.config), "engine": a.engine,
               "task_model": a.task_model if a.engine == "openai" else base_cfg["engine"]["model"]},
              open(os.path.join(wd, "split.json"), "w"), indent=1)
    for st in stages:
        sf = os.path.join(wd, f"stage_{st['name']}.json")
        if os.path.exists(sf):   # finished earlier: take its result
            texts = json.load(open(sf))["texts"]
            print(f"stage {st['name']}: done earlier, reusing {sf}", flush=True)
            continue
        comp = st["component"]
        t0 = time.time()
        print(f"stage {st['name']}: optimizing '{comp}' with {st.get('agents', gc.get('agents', 5))} agent(s), {st['rounds']} debate "
              f"round(s), {st['iterations']} proposals", flush=True)
        adapter = make_adapter(st, {k: v for k, v in texts.items() if k != comp})
        reflect_h = lambda prompt, ad=adapter: reflect(prompt.replace("<previous_attempts>", ad.attempts_block()))
        res = optimize(seed_candidate={comp: texts[comp]}, trainset=train, valset=val, adapter=adapter, reflection_lm=reflect_h,
                       reflection_prompt_template={comp: G.reflection_template(comp, seed_texts[comp],
                                                                                 (gc.get("gate") or {}).get("max_len_ratio", 3.0))},
                       reflection_minibatch_size=gc["minibatch"], stop_callbacks=[MaxCandidateProposalsStopper(st["iterations"])],
                       run_dir=os.path.join(wd, f"gepa_{st['name']}"), seed=T.get("seed", 1), display_progress_bar=False,
                       skip_perfect_score=False,   # a minibatch the parent already gets right still yields a proposal
                       raise_on_exception=True)
        best = res.best_candidate[comp]
        out = {"stage": st["name"], "component": comp, "seed_text": texts[comp], "best_text": best,
               "val_scores": res.val_aggregate_scores, "best_idx": res.best_idx, "candidates": [c[comp] for c in res.candidates],
               "metric_calls": res.total_metric_calls, "seconds": round(time.time() - t0), "attempts": adapter.attempts}
        texts = dict(texts, **{comp: best})
        out["texts"] = texts
        json.dump(out, open(sf, "w"), indent=1)
        print(f"stage {st['name']}: val score seed {res.val_aggregate_scores[0]:.3f} -> best {res.val_aggregate_scores[res.best_idx]:.3f} "
              f"({len(res.candidates)} candidates kept, {out['seconds']}s)", flush=True)

    # test configs, all on the base config's 100-item test sample:
    #   single_bare / single_tuned    one agent, the seed vs the tuned system prompt
    #   mas_prev_bare / mas_prev_tuned  the base config's panel with its previous debate prompt, seed vs tuned system prompt
    #   mas_tuned                     the panel with the tuned system prompt and the tuned debate message (if a revise stage ran)
    arms = {"single_bare": (seed_texts["system"], None, True), "single_tuned": (texts["system"], None, True),
            "mas_prev_bare": (seed_texts["system"], None, False), "mas_prev_tuned": (texts["system"], None, False)}
    if any(st["component"] == "revise" for st in stages):
        arms["mas_tuned"] = (texts["system"], texts["revise"], False)
    n_single = gc.get("test_samples", 4)   # single-agent arms: this many independent answers per item, reported as the mean
    for arm, (sys_t, rev_t, single) in arms.items():
        G.write_panel_config(os.path.join(wd, f"{arm}_config.yaml"), base_path, {"system": sys_t, "revise": rev_t},
                             single=n_single if single else False, note=f"{arm} ({wd})")
    write_summary(wd, spec["name"], seed_texts, texts, stages, reflect, judge, engine)
    print(f"done: {wd}/summary.md and the test configs " + ", ".join(f"{k}_config.yaml" for k in arms), flush=True)


def gc_agents(wd):
    try:
        import yaml
        return yaml.safe_load(open(json.load(open(os.path.join(wd, "split.json")))["config"])).get("agents", 5)
    except Exception:
        return "?"


def write_summary(wd, bench, seed_texts, texts, stages, reflect, judge, engine):
    L = [f"# GEPA run: {bench}", ""]
    cands = [json.loads(l) for st in stages for p in [os.path.join(wd, f"work_{st['name']}", "candidates.jsonl")]
             if os.path.exists(p) for l in open(p)]
    for st in stages:
        sf = os.path.join(wd, f"stage_{st['name']}.json")
        if not os.path.exists(sf):
            continue
        r = json.load(open(sf))
        L += [f"## Stage {st['name']} ({r['component']}, {st.get('agents', gc_agents(wd))} agent(s), {st['rounds']} debate rounds)", "",
              f"Validation score (mean per-item score; share mode = share of correct answers): seed {r['val_scores'][0]:.3f}, best "
              f"{r['val_scores'][r['best_idx']]:.3f} (candidate {r['best_idx']} of {len(r['candidates'])} kept); "
              f"{r['metric_calls']} item evaluations, {r['seconds']} s.", ""]
        cs = [c for c in cands if c["component"] == r["component"]]
        rej = sum(not c["gate"]["ok"] for c in cs)
        judged = {c["hash"]: c["gate"].get("judge") for c in cs}
        L += [f"Evaluations logged: {len(cs)}; rejected by the gate: {rej}. Judge scores of evaluated texts: "
              f"{sorted(v for v in judged.values() if v is not None)}.", "",
              "Seed:", "```", r["seed_text"], "```", "", "Best:", "```", r["best_text"], "```", ""]
    L += ["## Model usage", ""]
    for nm, lm in (("reflection", reflect), ("judge", judge)):
        L.append(f"- {nm} `{lm.model}`: {lm.usage}")
    if hasattr(engine, "usage"):
        L.append(f"- task model `{engine.model}`: {engine.usage}")
    open(os.path.join(wd, "summary.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
