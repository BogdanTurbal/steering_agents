"""How many requests fit on the GPU at once for a hybrid (linear-attention + full-attention) Qwen3.5/3.8 model in vLLM
0.25 — used to set max_num_seqs from the GPU's memory instead of a fixed number.

vLLM keeps one block pool for all layer groups. A block holds `block_size` tokens of one full-attention layer group, or
one linear-attention (Mamba-style) state of one layer group; block_size is chosen so both pages are the same size (784
tokens for Qwen3.8-27B). One running request of L tokens holds:
    ceil(L / block_size)              blocks for the full-attention group
  + n_mamba_groups * (k + spec)       state blocks (k = 2 with prefix caching, "align" mode; 1 without; spec = MTP tokens)
Check against a DeltaAI log (no MTP, prefix caching): 617 blocks; a 262,144-token request needs 335 + 3 * 2 = 341
blocks -> 1.81 requests, vLLM reported 1.84x.
Pool size = (GPU memory * utilization - weights - overhead) / (block bytes per pool slot). Overhead 4.8 GiB was measured
on the GH200 (97,871 MiB: 0.90 * 95.6 - 51.1 weights - 30.14 KV cache).
"""
import glob
import json
import math
import os
import subprocess

GiB = 1 << 30


def gpu_total_bytes():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0]) * (1 << 20)


def plan(model_dir, expected_tokens, gpu_mem=0.90, mtp=0, prefix_caching=True, overhead_gib=4.8, total_bytes=None,
         cap=512, floor=8):
    """Returns a dict with the numbers and max_num_seqs = requests of `expected_tokens` tokens (prompt + generation) that
    fit, clamped to [floor, cap]."""
    c = json.load(open(os.path.join(model_dir, "config.json")))
    t = c.get("text_config", c)
    types = t.get("layer_types") or []
    n_attn = sum(x == "full_attention" for x in types)
    n_lin = sum(x == "linear_attention" for x in types)
    kv_tok = 2 * t["num_key_value_heads"] * t["head_dim"] * 2                       # bf16 K+V, one layer, one token
    nk, nv, kd, vd = t["linear_num_key_heads"], t["linear_num_value_heads"], t["linear_key_head_dim"], t["linear_value_head_dim"]
    ssm = nv * kd * vd * 4                                                          # fp32 recurrent state
    conv = (2 * nk * kd + nv * vd) * (t["linear_conv_kernel_dim"] - 1) * 2           # bf16 conv state
    block = math.ceil((ssm + conv) / kv_tok / 16) * 16                               # attention page >= mamba page
    page = block * kv_tok
    slots = n_attn                                                                   # layers per group (16)
    n_groups_mamba = math.ceil(n_lin / slots)
    weights = sum(os.path.getsize(f) for f in glob.glob(os.path.join(model_dir, "*.safetensors")))
    total = total_bytes or gpu_total_bytes()
    kv_bytes = total * gpu_mem - weights - overhead_gib * GiB
    pool_slots = slots + (1 if mtp else 0)                                           # the MTP layer adds an attention layer
    n_blocks = int(kv_bytes // (pool_slots * page))
    per_req = math.ceil(expected_tokens / block) + n_groups_mamba * ((2 if prefix_caching else 1) + mtp) + (1 if mtp else 0)
    fit = n_blocks // per_req
    return {"gpu_total_gib": round(total / GiB, 2), "weights_gib": round(weights / GiB, 2), "kv_gib": round(kv_bytes / GiB, 2),
            "block_tokens": block, "pool_blocks": n_blocks, "blocks_per_request": per_req, "expected_tokens": expected_tokens,
            "requests_that_fit": fit, "max_num_seqs": max(floor, min(cap, fit))}
