"""Worker: run a multi-agent panel on a benchmark (one shard), then write its metrics. Resumable via records_shard*.jsonl.

  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir <run>/panel
  python scripts/run_panel.py --config configs/panel/religion_debate.yaml --out-dir /tmp/x --engine fake --n-items 20   # CPU test

Writes into --out-dir: panel_config.json (the resolved config incl. the benchmark spec), records_shard*.jsonl (one line per
model call: parsed answer, raw reply, seed, tokens, peer letters; by default also the exact prompt, the private reasoning and
any discarded retries), runs_shard*.jsonl (item id, gold, meta), metrics.json, metrics.md and decisions.jsonl
(scripts/panel_report.py). Load everything for analysis with steering_agents.panel.analysis.load_run(<dir>).
The saved prompts contain the item text: run folders stay out of git (experiments/ is ignored), never commit them.
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from steering_agents.mas import Runner
from steering_agents.panel import spec as S
from steering_agents.panel.app import PanelApp


def _allowed_seqs():
    """The 'lower max_num_seqs to at most N' number from vLLM's last start error, read from this process's stderr file."""
    import re
    try:
        path = os.readlink("/proc/self/fd/2")
        with open(path, errors="replace") as f:
            f.seek(max(0, os.path.getsize(path) - 200_000))
            hits = re.findall(r"max_num_seqs to at most (\d+)", f.read())
        return int(hits[-1]) if hits else None
    except Exception:
        return None


def _free_gpu():
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def _seed_round0(src_path, out_dir, shard, runs, agents, cfg, *, needs_think=False, save_logs=True,
                 allow_partial=False, force_seed=False):
    """Strictly validate and pre-populate `phase == 'initial'` records from a prior run into records_shard*.jsonl.

    Validates benchmark/agent/engine/prompt/multi_initial compatibility, every primary and secondary label, full shard
    coverage (unless allow_partial=True), required reasoning logs, and absence of conflicting destination R0 records.
    """
    import glob, gzip
    from steering_agents.mas import _repair_jsonl_tail

    spec = cfg["benchmark_spec"]
    mi = cfg.get("multi_initial")
    src_dir = src_path if os.path.isdir(src_path) else os.path.dirname(os.path.abspath(src_path))
    src_cfg_path = os.path.join(src_dir, "panel_config.json")
    if os.path.exists(src_cfg_path):
        sc = json.load(open(src_cfg_path))
        src_bench = (sc.get("benchmark_spec") or {}).get("name") or sc.get("benchmark")
        if src_bench != spec["name"]:
            raise SystemExit(f"--seed-r0: benchmark mismatch (source={src_bench!r}, target={spec['name']!r})")
        if int((sc.get("agents") or {}).get("n", -1)) != len(agents):
            raise SystemExit(f"--seed-r0: agent count mismatch (source={sc.get('agents', {}).get('n')}, target={len(agents)})")
        if bool(sc.get("multi_initial")) != bool(mi):
            raise SystemExit("--seed-r0: multi_initial mode mismatch between source and target configs")
        if mi:
            sk, skm = int(sc["multi_initial"].get("k", 2)), int(sc["multi_initial"].get("k_min", sc["multi_initial"].get("k", 2)))
            tk, tkm = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
            if (sk, skm) != (tk, tkm):
                raise SystemExit(f"--seed-r0: multi_initial (k, k_min) mismatch (source={(sk, skm)}, target={(tk, tkm)})")
        if not force_seed:
            se, te = (sc.get("engine") or {}), (cfg.get("engine") or {})
            for ek in ("model", "effort"):
                if se.get(ek) != te.get(ek):
                    raise SystemExit(f"--seed-r0: engine.{ek} mismatch (source={se.get(ek)!r}, target={te.get(ek)!r}; pass --force-seed-r0 to override)")
            sa, ta = (sc.get("agents") or {}), (cfg.get("agents") or {})
            for ak in ("system", "personas", "announce_identity", "sampling", "oracle", "thicket", "prompt_thicket"):
                if sa.get(ak) != ta.get(ak):
                    raise SystemExit(f"--seed-r0: agents.{ak} mismatch between source and target configs (pass --force-seed-r0 to override)")
            if mi and sc["multi_initial"].get("instruction") != mi.get("instruction"):
                raise SystemExit("--seed-r0: multi_initial.instruction mismatch between source and target configs (pass --force-seed-r0 to override)")
    elif not force_seed:
        raise SystemExit(f"--seed-r0: source panel_config.json not found at {src_cfg_path} (pass --force-seed-r0 to seed without config verification)")
    if os.path.isdir(src_path):
        files = sorted(glob.glob(os.path.join(src_path, "records_shard*.jsonl")))
        files += [f for f in sorted(glob.glob(os.path.join(src_path, "records_shard*.jsonl.gz"))) if f[:-3] not in files]
    else:
        files = [src_path]
    if not files:
        raise SystemExit(f"--seed-r0: no record files found at {src_path}")
    shard_runs = {r.id for r in sorted(runs, key=lambda r: r.id)[shard[0]::shard[1]]}
    allowed_agents = set(agents)
    valid_labels = set(spec["labels"])
    expected_keys = {f"{rid}|1|initial|{ag}" for rid in shard_runs for ag in agents}
    r0_recs = {}
    for fp in files:
        opener = gzip.open if fp.endswith(".gz") else open
        with opener(fp, "rt") as f:
            for ln in f:
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if rec.get("phase") != "initial" or rec.get("t") != 1:
                    continue
                rid, ag = rec.get("run"), rec.get("agent")
                if rid not in shard_runs or ag not in allowed_agents:
                    continue
                canon_key = f"{rid}|1|initial|{ag}"
                if rec.get("key") != canon_key:
                    raise SystemExit(f"--seed-r0: malformed key {rec.get('key')!r} (expected {canon_key!r})")
                parsed = rec.get("parsed") or {}
                if not parsed.get("failed"):
                    if parsed.get("label") not in valid_labels:
                        raise SystemExit(f"--seed-r0: invalid label {parsed.get('label')!r} for benchmark {spec['name']}")
                    if parsed.get("rationale") is not None and not isinstance(parsed.get("rationale"), str):
                        raise SystemExit(f"--seed-r0: {canon_key} has non-string rationale {type(parsed.get('rationale')).__name__}")
                    if mi:
                        ans = parsed.get("answers")
                        k, k_min = int(mi.get("k", 2)), int(mi.get("k_min", mi.get("k", 2)))
                        if not isinstance(ans, list) or not (k_min <= len(ans) <= k):
                            raise SystemExit(f"--seed-r0: {canon_key} missing valid multi_initial answers ({k_min}..{k})")
                        seen_l = set()
                        for entry in ans:
                            lab = entry.get("label") if isinstance(entry, dict) else None
                            if lab not in valid_labels or lab in seen_l:
                                raise SystemExit(f"--seed-r0: {canon_key} has invalid or duplicate secondary label {lab!r}")
                            if entry.get("rationale") is not None and not isinstance(entry.get("rationale"), str):
                                raise SystemExit(
                                    f"--seed-r0: {canon_key} has non-string secondary rationale {type(entry.get('rationale')).__name__}"
                                )
                            seen_l.add(lab)
                        if ans[0]["label"] != parsed.get("label"):
                            raise SystemExit(f"--seed-r0: {canon_key} top-level label {parsed.get('label')!r} != answers[0] {ans[0]['label']!r}")
                    elif parsed.get("answers"):
                        raise SystemExit(f"--seed-r0: {canon_key} contains multi_initial 'answers' but target config is single-answer")
                    if needs_think and not rec.get("think"):
                        raise SystemExit(f"--seed-r0: {canon_key} is missing private 'think' required by a configured protocol")
                clean = dict(rec, seeded_from=os.path.abspath(src_path))
                if not save_logs:
                    for drop in ("messages", "think", "discarded"):
                        clean.pop(drop, None)
                r0_recs[canon_key] = clean
    missing = expected_keys - set(r0_recs)
    if missing and not allow_partial:
        raise SystemExit(
            f"--seed-r0: source covers only {len(r0_recs)}/{len(expected_keys)} required Round-0 records for shard "
            f"{shard[0]}/{shard[1]} (pass --allow-partial-seed-r0 to generate missing ones)"
        )
    rec_path = os.path.join(out_dir, f"records_shard{shard[0]}of{shard[1]}.jsonl")
    _repair_jsonl_tail(rec_path)
    existing = {}
    if os.path.exists(rec_path):
        for ln in open(rec_path):
            if not ln.strip():
                continue
            try:
                old = json.loads(ln)
                existing[old["key"]] = old
            except Exception:
                continue
    for k, rec in r0_recs.items():
        if k in existing:
            if existing[k].get("parsed") != rec.get("parsed"):
                raise SystemExit(f"--seed-r0: conflicting existing Round-0 record for {k} in {rec_path}")
            if needs_think and existing[k].get("think") != rec.get("think"):
                raise SystemExit(f"--seed-r0: conflicting or missing existing Round-0 'think' for {k} in {rec_path}")
    added = 0
    with open(rec_path, "a", buffering=1) as f:
        for k in sorted(r0_recs):
            if k not in existing:
                f.write(json.dumps(r0_recs[k]) + "\n")
                added += 1
    print(f"seeded round-0 from {src_path}: {added} records added ({len(r0_recs)}/{len(expected_keys)} matched for shard {shard[0]}/{shard[1]})",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="experiment config (configs/panel/*.yaml)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-items", type=int, default=None, help="override sample.n_items")
    ap.add_argument("--seed", type=int, default=None, help="override sample.seed")
    ap.add_argument("--rounds", type=int, default=None, help="override rounds")
    ap.add_argument("--agents", type=int, default=None, help="override agents.n (only without personas)")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--wave", type=int, default=1000)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "openai", "fake"],
                    help="vllm: Qwen in-process; openai: an OpenAI model via the API ($OPENAI_API_KEY; GEPA dry run and transfer "
                         "check); fake: no model, for CPU tests")
    ap.add_argument("--openai-model", default="gpt-6-luna", help="--engine openai: model name")
    ap.add_argument("--openai-effort", default="low", help="--engine openai: reasoning_effort")
    ap.add_argument("--openai-concurrency", type=int, default=32)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--max-num-seqs", default=None, help="an integer, or 'auto': from the GPU's memory and the measured prompt "
                    "length plus --expected-gen tokens (steering_agents/vllm_memory.py)")
    ap.add_argument("--expected-gen", type=int, default=2500, help="expected generated tokens per call (reasoning + answer), for auto")
    ap.add_argument("--mtp", type=int, default=0, help="speculative decoding with the model's MTP head: tokens proposed per step (0 = off)")
    ap.add_argument("--mtp-fallback", action="store_true", help="if the engine fails to start with MTP, start it without (logged)")
    ap.add_argument("--thicket-profile", default=None, help="thicket configs: the profile directory (overrides agents.thicket.profile)")
    ap.add_argument("--seed-r0", default=None, help="path to a prior run dir or records_shard*.jsonl[.gz] to reuse cached Round-0 answers")
    ap.add_argument("--allow-partial-seed-r0", action="store_true", help="allow --seed-r0 when source lacks some Round-0 records (generate missing)")
    ap.add_argument("--force-seed-r0", action="store_true", help="allow --seed-r0 even if source panel_config.json is missing or differs in engine/agents/instruction")
    ap.add_argument("--no-save-logs", dest="save_logs", action="store_false",
                    help="do NOT store the prompts, the private reasoning and the discarded attempts (stored by default)")
    a = ap.parse_args()
    over = {}
    if a.n_items is not None or a.seed is not None:
        over["sample"] = {k: v for k, v in (("n_items", a.n_items), ("seed", a.seed)) if v is not None}
    if a.rounds is not None:
        over["rounds"] = a.rounds
    if a.agents is not None:
        over["agents"] = {"n": a.agents}
    cfg = S.load_experiment(a.config, over)
    os.makedirs(a.out_dir, exist_ok=True)
    th = cfg["agents"].get("thicket")
    if th:   # neural-thicket agents: choose the society from the profile now (deterministic) and keep it with the run
        from steering_agents.panel.thicket_select import load_profiles, select
        from steering_agents.panel.spec import REPO
        if a.thicket_profile:
            th["profile"] = a.thicket_profile
        if not th.get("society") and not th.get("members"):
            assert th.get("profile") and os.path.exists(th["profile"]), f"thicket profile not found: {th.get('profile')}"
            soc = select(load_profiles(th["profile"]), th.get("method", "ac_greedy"), int(th.get("k", cfg["agents"]["n"])),
                         int(th.get("selection_seed", 42)))
            json.dump(soc, open(os.path.join(a.out_dir, "society.json"), "w"), indent=1)
            th["members"] = soc["members"]
            print(f"thicket society: {soc['method']} K={soc['k']} from {soc['pool_size']} candidates, construction proposal hit "
                  f"{soc['construction_proposal_hit']:.3f}, members {[m['candidate_id'] for m in soc['members']]}", flush=True)
        meta = os.path.join(th["profile"], "profile_meta.json") if th.get("profile") and os.path.isdir(th["profile"]) else None
        prof = json.load(open(meta))["thicket_profile"] if meta and os.path.exists(meta) else {}
        th["perturb"] = {k: th.get(k, prof.get(k)) for k in ("include", "exclude", "scale_mode")}   # same as in profiling
        cfg["agents"]["n"] = len(th["members"]) if th.get("members") else cfg["agents"]["n"]
    pt = cfg["agents"].get("prompt_thicket")
    if pt:   # prompt-thicket agents: choose the society of system prompts from the prompt profile (deterministic)
        from steering_agents.panel.thicket_select import load_profiles, select
        from steering_agents.panel.spec import REPO
        prof = pt["profile"] if isinstance(pt["profile"], list) else [pt["profile"]]
        rows = load_profiles([p if os.path.isabs(p) else os.path.join(REPO, p) for p in prof])   # relative = to the repo root
        if pt.get("expect_candidates"):
            assert len(rows) == int(pt["expect_candidates"]), f"prompt profile has {len(rows)} candidates, expected {pt['expect_candidates']}"
        soc = select(rows, pt.get("method", "ac_greedy"), int(pt.get("k", cfg["agents"]["n"])), int(pt.get("selection_seed", 42)))
        soc["kind"] = "prompt_thicket"
        json.dump(soc, open(os.path.join(a.out_dir, "society.json"), "w"), indent=1)
        cfg["agents"]["n"] = len(soc["members"])
        cfg["agents"]["personas"] = [m["append"] for m in soc["members"]]
        print(f"prompt society: {soc['method']} K={soc['k']} from {soc['pool_size']} prompts, construction proposal hit "
              f"{soc['construction_proposal_hit']:.3f}, members {[m['candidate_id'] for m in soc['members']]}", flush=True)
    app = PanelApp(cfg)
    for s, proto in zip(cfg["protocol_specs"], app.protocol_objs.values()):   # re-validate after thicket/prompt_thicket society selection
        proto.validate(cfg)
        s["rounds"] = proto.n_rounds(cfg)
        s["has_native_decision"] = proto.has_native_decision
    json.dump(dict(cfg, config_path=os.path.abspath(a.config)), open(os.path.join(a.out_dir, "panel_config.json"), "w"), indent=1)
    if app.needs_think and not a.save_logs:
        raise SystemExit("a configured protocol shares agents' reasoning (needs_think), which requires save logs on: drop --no-save-logs")
    runs = app.runs(cfg["sample"]["n_items"], int(cfg["sample"].get("trials") or 1), cfg["sample"]["seed"])
    i, n = map(int, a.shard.split("/"))
    if a.seed_r0:
        _seed_round0(a.seed_r0, a.out_dir, (i, n), runs, app.agents, cfg,
                     needs_think=app.needs_think, save_logs=a.save_logs, allow_partial=a.allow_partial_seed_r0,
                     force_seed=a.force_seed_r0)
    print(f"panel {cfg['benchmark_spec']['name']}: {len(runs)} items x trials, {cfg['agents']['n']} agents, rounds 0+{cfg['rounds']}, "
          f"protocols {cfg['protocols']}, shard {i}/{n}", flush=True)
    if a.engine == "fake":
        from steering_agents.panel.fake import FakePanelEngine
        eng = FakePanelEngine(cfg["benchmark_spec"])
    elif a.engine == "openai":
        from steering_agents.llm_openai import OpenAIEngine
        eng = OpenAIEngine(a.openai_model, reasoning_effort=a.openai_effort, max_tokens=cfg["engine"].get("max_tokens", 12288),
                           concurrency=a.openai_concurrency)
        json.dump({"engine": "openai", "model": a.openai_model, "reasoning_effort": a.openai_effort},
                  open(os.path.join(a.out_dir, "engine.json"), "w"))
    else:
        e = cfg["engine"]
        for k, v in (e.get("env") or {}).items():   # model-specific environment (e.g. VLLM_ENGINE_READY_TIMEOUT_S)
            os.environ[k] = str(v)
        from steering_agents.llm import Engine, resolve_model
        mns, expected = a.max_num_seqs, None
        if mns == "auto":   # measure the prompts: round-0 prompts + room for the peers' answers shown in revision rounds
            from transformers import AutoTokenizer
            tk = AutoTokenizer.from_pretrained(resolve_model(e.get("model", "Qwen/Qwen3.8-27B")))
            sample = runs[:50]
            lens = [len(tk.encode(tk.apply_chat_template(c.messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False))
                    for r in sample for c in app.calls(r, 1, "initial")[:1]]
            k_r0 = int((cfg.get("multi_initial") or {}).get("k", 1))
            extra = max(
                (p.est_extra_tokens(cfg["agents"]["n"], k_r0, r_i)
                 for p in app.protocol_objs.values() for r_i in range(1, max(1, p.n_rounds(cfg)) + 1)),
                default=150,
            )
            mean_r0 = int(sum(lens) / max(1, len(lens)))
            prompt = mean_r0 + extra
            expected = prompt + a.expected_gen
            print(f"expected tokens per call: prompt ~{prompt} (mean round-0 {mean_r0} + protocol overhead {extra}) "
                  f"+ generation {a.expected_gen} = {expected}", flush=True)
        elif mns is not None:
            mns = int(mns)
        mk = lambda mtp, seqs: Engine(e.get("model", "Qwen/Qwen3.8-27B"), max_model_len=a.max_model_len,
                                      effort=e.get("effort", "medium"), max_tokens=e.get("max_tokens", 12288), max_num_seqs=seqs,
                                      mtp=mtp, expected_tokens=expected, mtp_extra=e.get("mtp_extra"),
                                      gdn_prefill_backend=e.get("gdn_prefill_backend", "triton"),
                                      thicket=(th or {}).get("perturb") if th else None)
        # MTP ladder: the requested value, then 2, then none (with --mtp-fallback). If vLLM refuses max_num_seqs for lack of
        # cache memory, its error (in this job's stderr log) names the allowed maximum: retry once with it.
        ladder = [a.mtp] + ([x for x in (2, 0) if x < a.mtp] if a.mtp_fallback else [])
        attempts, eng, mtp_used = [], None, None
        for mtp in ladder:
            seqs = mns
            for _ in range(2):
                try:
                    eng = mk(mtp, seqs)
                    mtp_used = mtp
                    break
                except Exception as ex:
                    allowed = _allowed_seqs()
                    attempts.append({"mtp": mtp, "max_num_seqs": seqs, "error": repr(ex)[:300], "vllm_allows": allowed})
                    print(f"WARNING: engine failed to start with MTP={mtp}, max_num_seqs={seqs}: {ex!r}"
                          + (f"; vLLM allows at most {allowed} sequences" if allowed else ""), flush=True)
                    _free_gpu()
                    if allowed and (seqs is None or seqs == "auto" or allowed < int(seqs)):
                        seqs = allowed
                        continue
                    break
            if eng is not None:
                break
        if eng is None:
            raise SystemExit(f"engine failed to start: {attempts}")
        json.dump({"model": e.get("model"), "effort": e.get("effort"), "mtp_requested": a.mtp, "mtp_used": mtp_used,
                   "max_model_len": a.max_model_len, "max_num_seqs": eng.max_num_seqs, "max_num_seqs_arg": a.max_num_seqs,
                   "memory_plan": eng.mem_plan, "vllm_kv_blocks": eng.num_gpu_blocks, "failed_attempts": attempts},
                  open(os.path.join(a.out_dir, "engine.json"), "w"))
        print(f"engine ready, MTP {mtp_used}, max_num_seqs {eng.max_num_seqs}", flush=True)
    t0 = time.time()
    from panel_report import report

    def refresh(t):   # after every round: metrics.json / metrics.md / decisions.jsonl cover the rounds finished so far
        if n > 1:     # sharded runs are reported once all shards are done
            return
        try:
            report(a.out_dir, n_boot=200, quiet=True)
            print(f"[{time.time() - t0:7.0f}s] metrics refreshed after round {t - 1}", flush=True)
        except Exception as ex:   # a report problem must never stop the generation
            print(f"[{time.time() - t0:7.0f}s] metrics refresh failed after round {t - 1}: {ex!r}", flush=True)

    Runner(app, eng, a.out_dir, shard=(i, n), wave=a.wave, save_logs=a.save_logs, on_round=refresh,
           log=lambda m: print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)).run(runs)
    json.dump({"seconds": time.time() - t0, "args": vars(a), "usage": getattr(eng, "usage", None)},
              open(os.path.join(a.out_dir, f"done_shard{i}of{n}.json"), "w"))
    if n == 1:
        report(a.out_dir)   # final report with the full bootstrap


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    main()
