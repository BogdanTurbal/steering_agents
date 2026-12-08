"""Cluster profiles: everything machine-specific (paths, Slurm account/partitions/resources, env activation, vLLM sizes).

Profiles live in configs/clusters/<name>.yaml. Selection order: explicit name (--cluster) > $STEERING_CLUSTER > auto-detect
(hostname matched against each profile's `detect.hostname_regex`). An optional configs/clusters/<name>.local.yaml (gitignored)
is deep-merged on top for personal overrides. The legacy environment variables still win over the files:
STEERING_ENV_SETUP, STEERING_TMP, STEERING_EXPERIMENTS, HF_HOME, SLURM_GPU_PARTITION, SLURM_CPU_PARTITION, SLURM_ACCOUNT, MAIL_USER.
Values may use ${USER}, ${HOME}, ${REPO} (the repository root) and any other environment variable.

Kept compatible with Python 3.6 (the system python3 on DeltaAI) so env/setup_env.sh can read a profile before conda exists.

  python steering_agents/cluster.py                 # show the detected profile
  python steering_agents/cluster.py --cluster della --shell   # CL_* shell exports (used by env/setup_env.sh)
"""
import copy
import os
import re
import shlex
import socket
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_DIR = os.path.join(REPO, "configs", "clusters")

DEFAULTS = {
    "name": "generic",
    "description": "",
    "detect": {"hostname_regex": ""},
    "paths": {"hf_home": "${HOME}/.cache/huggingface", "experiments": "${REPO}/experiments", "tmp": "/tmp", "pip_cache": "", "build_tmp": "", "seccodeplt": ""},
    "env": {"modules": [], "conda_root": "", "conda_install": "none", "env_name": "steering_agents", "setup": "", "exports": {}},
    "slurm": {"account": "", "account_on_cpu_jobs": True, "gpu_partition": "gpu", "cpu_partition": "cpu", "constraint": "",
              "gres": "gpu:1", "gpu_job": {"cpus": 8, "mem": "128G"}, "cpu_job": {"cpus": 8, "mem": "32G"},
              "extra": [], "mail_user": ""},
    "vllm": {"max_model_len": 262144, "max_num_seqs": 1000},
}
LEGACY_ENV = {   # environment variable -> (section, key)
    "STEERING_ENV_SETUP": ("env", "setup"), "STEERING_TMP": ("paths", "tmp"), "STEERING_EXPERIMENTS": ("paths", "experiments"),
    "HF_HOME": ("paths", "hf_home"), "SLURM_GPU_PARTITION": ("slurm", "gpu_partition"),
    "SLURM_CPU_PARTITION": ("slurm", "cpu_partition"), "SLURM_ACCOUNT": ("slurm", "account"), "MAIL_USER": ("slurm", "mail_user"),
}


def _load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _expand(x):
    if isinstance(x, str):
        return os.path.expandvars(x.replace("${REPO}", REPO))
    if isinstance(x, list):
        return [_expand(v) for v in x]
    if isinstance(x, dict):
        return {k: _expand(v) for k, v in x.items()}
    return x


def available():
    return sorted(f[:-5] for f in os.listdir(CONFIG_DIR) if f.endswith(".yaml") and not f.endswith(".local.yaml"))


def detect(hostname=None):
    """Profile name for this machine: $STEERING_CLUSTER, else the first profile whose hostname_regex matches, else 'generic'."""
    if os.environ.get("STEERING_CLUSTER"):
        return os.environ["STEERING_CLUSTER"]
    host = hostname or socket.getfqdn()
    for name in available():
        rx = (_load_yaml(os.path.join(CONFIG_DIR, name + ".yaml")).get("detect") or {}).get("hostname_regex")
        if rx and re.search(rx, host):
            return name
    return "generic"


def load(name=None, use_env=True):
    """Resolved profile dict (defaults < <name>.yaml < <name>.local.yaml < legacy environment variables)."""
    name = name or detect()
    cfg = copy.deepcopy(DEFAULTS)
    if name != "generic":
        path = os.path.join(CONFIG_DIR, name + ".yaml")
        if not os.path.exists(path):
            raise SystemExit("unknown cluster '%s' (profiles: %s)" % (name, ", ".join(available())))
        cfg = _merge(cfg, _load_yaml(path))
        local = os.path.join(CONFIG_DIR, name + ".local.yaml")
        if os.path.exists(local):
            cfg = _merge(cfg, _load_yaml(local))
    cfg["name"] = name
    if use_env:
        for var, (sec, key) in LEGACY_ENV.items():
            if os.environ.get(var):
                cfg[sec][key] = os.environ[var]
    cfg = _expand(cfg)
    if not cfg["env"]["setup"]:
        cfg["env"]["setup"] = env_setup(cfg)
    return cfg


def env_setup(cfg):
    """Shell snippet that activates the environment on a compute node (module loads + conda activate)."""
    e = cfg["env"]
    parts = []
    if e["modules"]:
        parts.append("module load " + " ".join(e["modules"]))
    root = e["conda_root"] or "$(conda info --base)"
    parts.append('source "%s/etc/profile.d/conda.sh"' % root)
    parts.append("conda activate " + e["env_name"])
    return "; ".join(parts)


def experiments_dir(name=None):
    return load(name)["paths"]["experiments"]


def shell_exports(cfg):
    e, p = cfg["env"], cfg["paths"]
    kv = {"CL_NAME": cfg["name"], "CL_ENV_NAME": e["env_name"], "CL_CONDA_ROOT": e["conda_root"],
          "CL_CONDA_INSTALL": e["conda_install"], "CL_MODULES": " ".join(e["modules"]), "CL_PIP_CACHE": p["pip_cache"], "CL_BUILD_TMP": p["build_tmp"],
          "CL_HF_HOME": p["hf_home"], "CL_EXPERIMENTS": p["experiments"], "CL_SETUP": e["setup"]}
    return "\n".join("export %s=%s" % (k, shlex.quote(str(v))) for k, v in kv.items())


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--cluster", default=None)
    ap.add_argument("--shell", action="store_true", help="print CL_* exports for bash eval")
    a = ap.parse_args()
    c = load(None if a.cluster in (None, "", "unknown") else a.cluster)
    print(shell_exports(c) if a.shell else json.dumps(c, indent=1))
