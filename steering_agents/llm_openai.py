"""OpenAI engine: the same stream()/chat() interface as llm.Engine, backed by the OpenAI API instead of an in-process vLLM.

Used for the GEPA dry run (a hosted model such as gpt-6-luna stands in for Qwen, so the whole loop can be tested without a GPU)
and for the transfer check (the tuned prompts run on a second model). The API key comes from $OPENAI_API_KEY.

Hosted reasoning models do not return their reasoning and choose their own sampling, so: think is "", think_tokens is the
reasoning-token count the API reports (0 if it reports none), temperature / top_p / top_k are not sent. The per-request seed is
sent but hosted models may ignore it, so runs are not exactly repeatable.
"""
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from .llm import Out


class OpenAIEngine:
    def __init__(self, model, reasoning_effort=None, max_tokens=12288, concurrency=32, timeout=900.0, api_key=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, timeout=timeout, max_retries=4)   # api_key None -> $OPENAI_API_KEY
        self.model, self.reasoning_effort, self.max_tokens, self.concurrency = model, reasoning_effort, max_tokens, concurrency
        self.max_num_seqs, self.mem_plan, self.num_gpu_blocks = concurrency, None, None   # fields run_panel.py records
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "failed": 0}
        self._lock = threading.Lock()

    def _one(self, messages, seed):
        kw = dict(model=self.model, messages=messages, max_completion_tokens=self.max_tokens, seed=seed)
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        try:
            r = self.client.chat.completions.create(**kw)
        except Exception as ex:   # one failed request must not stop the batch; the Runner re-samples unparsable replies
            with self._lock:
                self.usage["failed"] += 1
            return Out(None, 0, 0, f"error: {type(ex).__name__}: {str(ex)[:300]}")
        c, u = r.choices[0], r.usage
        with self._lock:
            self.usage["calls"] += 1
            if u:
                self.usage["input_tokens"] += u.prompt_tokens or 0
                self.usage["output_tokens"] += u.completion_tokens or 0
        details = getattr(u, "completion_tokens_details", None) if u else None
        think = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        text = (c.message.content or "").strip()
        return Out(text or None, think, (u.completion_tokens or 0) if u else 0, c.finish_reason or "stop", "")

    def stream(self, batch, probes=None):
        """batch: list of (messages, seed). Yields (index, Out) as each request finishes."""
        if probes and any(probes):
            raise NotImplementedError("confidence probes need the in-process engine (steering_agents/llm.py)")
        if not batch:
            return
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(batch))) as ex:
            futs = {ex.submit(self._one, m, s): i for i, (m, s) in enumerate(batch)}
            for f in as_completed(futs):
                yield futs[f], f.result()

    def chat(self, batch):
        res = [None] * len(batch)
        for i, o in self.stream(batch):
            res[i] = o
        return res


def text_lm(model, reasoning_effort=None, max_tokens=16000, api_key=None):
    """A prompt -> text function on the OpenAI API (GEPA's reflection model, the naturalness judge)."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key, timeout=900.0, max_retries=4)
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def call(prompt):
        msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        kw = dict(model=model, messages=msgs, max_completion_tokens=max_tokens)
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        r = client.chat.completions.create(**kw)
        usage["calls"] += 1
        if r.usage:
            usage["input_tokens"] += r.usage.prompt_tokens or 0
            usage["output_tokens"] += r.usage.completion_tokens or 0
        return r.choices[0].message.content or ""

    call.usage, call.model, call.effort = usage, model, reasoning_effort
    return call
