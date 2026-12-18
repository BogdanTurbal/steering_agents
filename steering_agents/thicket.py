"""Neural-thicket agents (Zhao et al. 2026, "When Debate Helps", arXiv 2610.04686; Gan & Isola, "Neural thickets"):
an agent is the base model with seeded Gaussian noise added to its weights, theta_m = theta_0 + sigma * eps(seed_m).

Here the perturbation runs INSIDE the vLLM engine, so one model load serves every agent:
  - ThicketWorkerExtension is passed to vLLM as `worker_extension_cls`; its methods run on the GPU worker through
    LLM.collective_rpc (the same mechanism RLHF weight updates use).
  - thicket_init keeps a CPU snapshot of the selected weights; thicket_apply(seed, sigma) adds seeded noise in place;
    thicket_restore copies the snapshot back, so the base model is restored bit for bit (checked).
  - After every weight change the prefix cache must be reset: cached keys/values (and Mamba states) were computed with the
    previous weights. Engine.set_agent does both (steering_agents/llm.py).

Same semantics as the paper's GaussianPerturber (when_debate_helps/perturbation.py): floating-point parameters only,
optional include / exclude regular expressions, scale "absolute" (sigma) or "rms_relative" (sigma * RMS of the tensor), one
generator per device seeded with the agent seed, parameters visited in named_parameters() order. Two differences, neither
of which changes the distribution of the noise: vLLM fuses some weights (qkv_proj, gate_up_proj), so tensor boundaries
differ from the Hugging Face layout, and noise is drawn in chunks (memory: the KV cache already fills most of the GPU).
So seed s does not reproduce the paper's agent s; it is an agent from the same distribution.
"""
import re

import torch

CHUNK = 1 << 26   # elements per noise chunk (64M: 128 MB in bf16)


def select_parameters(model, include=None, exclude=None):
    inc, exc = re.compile(include) if include else None, re.compile(exclude) if exclude else None
    out = []
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            continue
        if inc and not inc.search(name):
            continue
        if exc and exc.search(name):
            continue
        out.append((name, p))
    if not out:
        raise ValueError("no parameters matched the perturbation filters")
    return out


class Perturber:
    """Seeded Gaussian weight noise with exact restore, on any torch module (also used directly in the CPU tests)."""

    def __init__(self, model, include=None, exclude=None, scale_mode="absolute", verify_restore=True):
        if scale_mode not in ("absolute", "rms_relative"):
            raise ValueError("scale_mode must be 'absolute' or 'rms_relative'")
        self.params = select_parameters(model, include, exclude)
        self.scale_mode, self.verify_restore = scale_mode, verify_restore
        self.snapshot = {n: p.detach().to("cpu", copy=True) for n, p in self.params}
        self.active = None

    def stats(self):
        return {"tensors": len(self.params), "parameters": sum(p.numel() for _, p in self.params),
                "snapshot_gib": round(sum(t.numel() * t.element_size() for t in self.snapshot.values()) / 2 ** 30, 2)}

    @torch.no_grad()
    def apply(self, seed, sigma):
        if self.active is not None:
            raise RuntimeError(f"a perturbation is already active: {self.active}")
        if sigma < 0:
            raise ValueError("sigma must be non-negative")
        gens = {}
        for _, p in self.params:
            if p.device not in gens:
                gens[p.device] = torch.Generator(device=p.device).manual_seed(int(seed))
            scale = float(sigma)
            if self.scale_mode == "rms_relative":
                scale *= float(p.detach().float().square().mean().sqrt())
            flat = p.data.view(-1)
            for i in range(0, flat.numel(), CHUNK):
                part = flat[i:i + CHUNK]
                part.add_(torch.randn(part.shape, dtype=p.dtype, device=p.device, generator=gens[p.device]), alpha=scale)
        self.active = (int(seed), float(sigma))

    @torch.no_grad()
    def restore(self):
        if self.active is None:
            return
        for n, p in self.params:
            p.data.copy_(self.snapshot[n].to(p.device, non_blocking=False))
        if self.verify_restore:
            bad = [n for n, p in self.params if not torch.equal(p.detach().cpu(), self.snapshot[n])][:5]
            if bad:
                raise AssertionError(f"exact restore failed for {bad}")
        self.active = None

    @torch.no_grad()
    def checksum(self):
        """A cheap fingerprint of the current weights (sum of a few tensors), to log that an agent is really active."""
        return float(sum(p.detach().float().sum() for _, p in self.params[:8]))


def _worker_model(worker):
    mr = getattr(worker, "model_runner", None)
    if mr is not None and hasattr(mr, "get_model"):
        return mr.get_model()
    if mr is not None and hasattr(mr, "model"):
        return mr.model
    raise RuntimeError("cannot find the model on the vLLM worker")


class ThicketWorkerExtension:
    """Mixed into the vLLM worker (EngineArgs.worker_extension_cls = 'steering_agents.thicket.ThicketWorkerExtension').
    Only the target model is perturbed; an MTP draft head (model_runner.drafter) stays the base one: speculative decoding
    only proposes tokens and rejection sampling keeps the perturbed model's distribution (greedy: exact)."""

    def thicket_init(self, include=None, exclude=None, scale_mode="absolute", verify_restore=True):
        self._thicket = Perturber(_worker_model(self), include, exclude, scale_mode, verify_restore)
        return self._thicket.stats()

    def thicket_apply(self, seed, sigma):
        self._thicket.apply(seed, sigma)
        torch.cuda.synchronize()
        return self._thicket.checksum()

    def thicket_restore(self):
        self._thicket.restore()
        torch.cuda.synchronize()
        return self._thicket.checksum()
