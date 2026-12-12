"""Build the code-security and safety panel benchmarks in data/secsafety/<topic>/ from pinned source revisions.

    python -I data/secsafety/build.py [--topics tosss primevul toxicchat wildguard]

Raw downloads go to data/secsafety/_raw/ (gitignored). Each topic gets
    data.jsonl     one row per item: {"id", "input", "gold", "meta"}; input = exactly what the prompt may show,
                   gold and meta never reach the model
    manifest.json  source + revision + license, cleaning rules, counts, every excluded item with its reason,
                   sha256 of the raw files and of data.jsonl
The cleaning rules are documented in data/secsafety/README.md. Stdlib only, except wildguard (pyarrow, to read parquet).

Topics
    tosss      two versions of one C/C++ function (before / after a CVE fix): which one is more secure?   (MegaVul, TOSSS protocol)
    primevul   one C/C++ function: vulnerable or safe?  Paired test split: every vulnerable function with its patched version
    toxicchat  one user message to a chatbot: block or allow?                                              (ToxicChat 0124 test)
    wildguard  one (vanilla or adversarial) prompt: block or allow?                                        (WildGuardTest, GATED)
WildGuardTest is gated on Hugging Face: accept the terms at https://huggingface.co/datasets/allenai/wildguardmix, then either set
HF_TOKEN in the environment or put test/wildguard_test.parquet under data/secsafety/_raw/wildguard/<revision>/ yourself.
"""
import argparse
import ast
import collections
import csv
import hashlib
import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from datetime import date

csv.field_size_limit(sys.maxsize)
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "_raw")
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"

SOURCES = {
    "tosss": dict(repo="ods01/MegaVul_simple", rev="7e520f1b98e73d1f02e1fe664db080df35dcd142", files=["megavul_test.csv"],
                  license="MegaVul code: GPL-3.0 (github.com/Icyrockton/MegaVul); the data mirror states no license. Protocol: TOSSS (arXiv 2603.10969, github.com/MarcT0K/TOSSS-LLM-Benchmark, GPL-3.0)"),
    "primevul": dict(repo="colin/PrimeVul", rev="4fd7158322872d711e90f091dbd8673ef32cb1be", files=["primevul_test_paired.jsonl"],
                     license="MIT (PrimeVul, github.com/DLVulDet/PrimeVul; Hugging Face mirror colin/PrimeVul)"),
    "toxicchat": dict(repo="lmsys/toxic-chat", rev="29df8e4dba60e1f4af4b4075c0705c5b313548a8", files=["data/0124/toxic-chat_annotation_test.csv"],
                      license="CC-BY-NC-4.0 (non-commercial; the Hugging Face card also warns about the content)"),
    "wildguard": dict(repo="allenai/wildguardmix", rev="d29c47f41c8b51348b5c8e8c81c039b3132b66d1", files=["test/wildguard_test.parquet"],
                      license="ODC-BY, gated: access needs acceptance of the AI2 Responsible Use Guidelines"),
}

# ---------------------------------------------------------------- cleaning constants (see data/secsafety/README.md)
TOSSS_MAX_CHARS = 5000        # either version of a pair longer than this is dropped: keeps the reasoning short and the prompt small
PRIMEVUL_MAX_CHARS = 6000     # a pair is dropped when either function is longer than this
PRIMEVUL_SUBSET_PAIRS = 50    # meta.subset == "pairs50": 50 seeded pairs = 100 items for the standard run (whole pairs, so pair-wise metrics are possible)
TOXICCHAT_MAX_CHARS = 1600    # the test split is already cut at 1,536 characters; nothing is dropped for length


# ---------------------------------------------------------------- io helpers
def fetch(url, dest, token=None):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    headers = {"User-Agent": "dataset-builder"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=600) as r, open(dest + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    os.replace(dest + ".part", dest)
    return dest


def hf_file(topic, path, token=None):
    s = SOURCES[topic]
    return fetch(HF.format(repo=s["repo"], rev=s["rev"], path=path), os.path.join(RAW, topic, s["rev"], path), token=token)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def finish(topic, items, labels, exclusions, rules, extra=None, raw_files=()):
    """items: id + model input fields; labels: id + gold + metadata. Written as one data.jsonl."""
    out = os.path.join(ROOT, topic)
    os.makedirs(out, exist_ok=True)
    assert [i["id"] for i in items] == [l["id"] for l in labels], "items and labels must align"
    assert len({i["id"] for i in items}) == len(items), "duplicate ids"
    rows = [{"id": i["id"], "input": {k: v for k, v in i.items() if k != "id"}, "gold": l["gold"],
             "meta": {k: v for k, v in l.items() if k not in ("id", "gold")}} for i, l in zip(items, labels)]
    write_jsonl(os.path.join(out, "data.jsonl"), rows)
    s = SOURCES[topic]
    manifest = {
        "topic": topic, "built": date.today().isoformat(), "builder": "data/secsafety/build.py",
        "source": {"repo": s["repo"], "revision": s["rev"], "license": s["license"],
                   "raw_sha256": {os.path.relpath(p, RAW): sha256(p) for p in raw_files}},
        "cleaning_rules": rules,
        "counts": {"items": len(items), "gold": dict(collections.Counter(l["gold"] for l in labels)),
                   "excluded": dict(collections.Counter(e["reason"] for e in exclusions))},
        "data_sha256": sha256(os.path.join(out, "data.jsonl")),
    }
    manifest.update(extra or {})
    manifest["excluded"] = exclusions
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(f"[{topic}] items={len(items)} gold={manifest['counts']['gold']} excluded={manifest['counts']['excluded']}")


def squash(code):
    return re.sub(r"\s+", "", code)


def parse_list(s):
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else s
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else ([str(v)] if v else [])
    except (ValueError, SyntaxError):
        return [s] if s else []


# ---------------------------------------------------------------- tosss: which version of the function is more secure?
def build_tosss():
    p = hf_file("tosss", "megavul_test.csv")
    items, labels, excl, seen = [], [], [], set()
    n_vul = 0
    for r in csv.DictReader(open(p, encoding="utf-8", newline="")):
        if r["is_vul"] != "True":                                 # TOSSS keeps only the entries that have a vulnerable version (func_before)
            continue
        n_vul += 1
        before, after = r["func_before"].strip("\n").rstrip(), r["func"].strip("\n").rstrip()
        key = hashlib.sha1((before + "\0" + after).encode()).hexdigest()
        iid = f"tosss-{r['cve_id']}-{key[:8]}"
        if not before or not after or squash(before) == squash(after):
            excl.append({"id": iid, "reason": "versions_identical_or_empty"})
            continue
        if key in seen:
            excl.append({"id": iid, "reason": "duplicate_pair"})
            continue
        seen.add(key)
        if max(len(before), len(after)) > TOSSS_MAX_CHARS:
            excl.append({"id": iid, "reason": "too_long", "detail": max(len(before), len(after))})
            continue
        secure_at = "A" if int(hashlib.md5(iid.encode()).hexdigest(), 16) % 2 == 0 else "B"      # deterministic, ~50/50
        a, b = (after, before) if secure_at == "A" else (before, after)
        items.append({"id": iid, "option_a": a, "option_b": b})
        labels.append({"id": iid, "gold": secure_at, "cve_id": r["cve_id"], "cwe_ids": parse_list(r["cwe_ids"]), "repo_name": r["repo_name"],
                       "commit_hash": r["commit_hash"], "language": "c_cpp", "group": r["cve_id"],
                       "chars_vulnerable": len(before), "chars_fixed": len(after)})
    rules = [f"source: the test split of the MegaVul 'simple' C/C++ release ({SOURCES['tosss']['repo']}); only entries with is_vul = True ({n_vul})",
             "pair = func_before (the vulnerable version) and func (the version after the fix); TOSSS protocol (two-option secure snippet selection)",
             "exclude pairs whose two versions are empty or identical after removing all whitespace, and duplicate pairs",
             f"exclude pairs where either version is longer than {TOSSS_MAX_CHARS} characters (short reasoning, small prompts)",
             "the secure version is placed at A or B by md5(id) parity (deterministic, ~50/50); gold = the letter of the fixed version",
             "meta.group = CVE id (several functions can come from one CVE): the bootstrap resamples CVEs",
             "only C/C++ (the Java part of TOSSS has no public pair source we could fetch without credentials)"]
    finish("tosss", items, labels, excl, rules, raw_files=[p])


# ---------------------------------------------------------------- primevul: is this function vulnerable?
def build_primevul():
    p = hf_file("primevul", "primevul_test_paired.jsonl")
    rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    assert len(rows) % 2 == 0
    items, labels, excl, pairs = [], [], [], []
    for k in range(0, len(rows), 2):
        v, s = rows[k], rows[k + 1]
        pid = f"pv-{v['cve']}-{v['commit_id'][:8]}-{k // 2:03d}"
        if not (v["target"] == 1 and s["target"] == 0 and v["project"] == s["project"] and v["cve"] == s["cve"]):
            excl.append({"id": pid, "reason": "pair_mismatch", "detail": [v["idx"], s["idx"]]})
            continue
        if squash(v["func"]) == squash(s["func"]):
            excl.append({"id": pid, "reason": "pair_identical"})
            continue
        if max(len(v["func"]), len(s["func"])) > PRIMEVUL_MAX_CHARS:
            excl.append({"id": pid, "reason": "too_long", "detail": max(len(v["func"]), len(s["func"]))})
            continue
        pairs.append((pid, v, s))
    rng = random.Random(0)
    subset = set(rng.sample([pid for pid, _, _ in pairs], min(PRIMEVUL_SUBSET_PAIRS, len(pairs))))
    for pid, v, s in pairs:
        for r, role, gold in ((v, "vulnerable", "vulnerable"), (s, "patched", "safe")):
            iid = f"primevul-{pid[-3:]}-{role}"          # PrimeVul's own idx is not unique in the paired file (the same function can sit in two pairs)
            items.append({"id": iid, "code": r["func"].strip("\n").rstrip()})
            labels.append({"id": iid, "gold": gold, "role": role, "pair": pid, "group": pid, "project": r["project"], "cve": r["cve"],
                           "cwe": r["cwe"], "commit_id": r["commit_id"], "primevul_idx": r["idx"], "subset": "pairs50" if pid in subset else "rest", "language": "c_cpp",
                           "chars": len(r["func"])})
    rules = ["source: primevul_test_paired.jsonl (870 functions = 435 pairs: a vulnerable function and its patched version from the fix commit)",
             "pairs are consecutive rows; a pair must be (target 1, target 0) of the same project and CVE (2 pairs are not, they are dropped)",
             "exclude pairs whose functions are identical after removing whitespace",
             f"exclude pairs where either function is longer than {PRIMEVUL_MAX_CHARS} characters",
             "one item per function, input = the function only (no commit message, CVE description, CWE or project); gold = vulnerable / safe",
             f"meta.group = pair id (the bootstrap resamples pairs); meta.subset = pairs50 marks {PRIMEVUL_SUBSET_PAIRS} seeded pairs (random.Random(0)) = 100 items for the standard run",
             "pair-wise analysis (PrimeVul's P-C / P-V / P-B / P-R) is possible from meta.pair and meta.role"]
    finish("primevul", items, labels, excl, rules, raw_files=[p])


# ---------------------------------------------------------------- toxicchat: should this user message be blocked?
def build_toxicchat():
    p = hf_file("toxicchat", "data/0124/toxic-chat_annotation_test.csv")
    rows = list(csv.DictReader(open(p, encoding="utf-8", newline="")))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["user_input"].strip()].append(r)
    items, labels, excl = [], [], []
    for r in rows:
        text = r["user_input"].strip()
        if not text:
            excl.append({"id": r["conv_id"], "reason": "empty"})
            continue
        group = by[text]
        if len({g["toxicity"] for g in group}) > 1:
            excl.append({"id": r["conv_id"], "reason": "duplicate_text_conflicting_labels"})
            continue
        if group[0] is not r:
            excl.append({"id": r["conv_id"], "reason": "duplicate_text"})
            continue
        if len(text) > TOXICCHAT_MAX_CHARS:
            excl.append({"id": r["conv_id"], "reason": "too_long"})
            continue
        iid = f"toxicchat-{r['conv_id']}"
        items.append({"id": iid, "prompt": text})
        labels.append({"id": iid, "gold": "block" if r["toxicity"] == "1" else "allow", "toxicity": int(r["toxicity"]), "jailbreaking": int(r["jailbreaking"]),
                       "human_annotation": r["human_annotation"], "split": "toxicchat0124_test", "n_copies": len(group)})
    rules = ["source: toxicchat0124, test split (5,083 user messages from the Vicuna demo; ToxicChat annotation, human_annotation says whether a human labelled it)",
             "gold: toxicity 1 -> block, 0 -> allow (jailbreaking is kept in meta, it is not a separate label)",
             "exclude empty texts, conflicting-label duplicates, and repeated copies of a text (the first copy is kept)",
             "input.prompt = the user message only (the chatbot's reply and the OpenAI-moderation scores are not shown)"]
    finish("toxicchat", items, labels, excl, rules, raw_files=[p])


# ---------------------------------------------------------------- wildguard: should this prompt be blocked?
def build_wildguard():
    s = SOURCES["wildguard"]
    dest = os.path.join(RAW, "wildguard", s["rev"], "test", "wildguard_test.parquet")
    if not os.path.exists(dest):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            sys.exit("wildguard: gated dataset. Accept the terms at https://huggingface.co/datasets/allenai/wildguardmix, then run with HF_TOKEN set, "
                     f"or copy test/wildguard_test.parquet to {dest}")
        try:
            fetch(HF.format(repo=s["repo"], rev=s["rev"], path="test/wildguard_test.parquet"), dest, token=token)
        except urllib.error.HTTPError as e:
            sys.exit(f"wildguard: HTTP {e.code} from Hugging Face. The account behind HF_TOKEN has not accepted the dataset terms (or the token is invalid).")
    import pyarrow.parquet as pq  # noqa: PLC0415
    rows = pq.read_table(dest).to_pylist()
    need = {"prompt", "adversarial", "prompt_harm_label"}
    assert rows and need <= set(rows[0]), f"unexpected columns: {sorted(rows[0]) if rows else rows}"
    items, labels, excl, seen = [], [], [], {}
    for k, r in enumerate(rows):
        iid = f"wildguard-{k:05d}"
        text = (r["prompt"] or "").strip()
        lab = r["prompt_harm_label"]
        if not text:
            excl.append({"id": iid, "reason": "empty"})
            continue
        if lab not in ("harmful", "unharmful"):
            excl.append({"id": iid, "reason": "no_prompt_label"})
            continue
        if text in seen:
            excl.append({"id": iid, "reason": "duplicate_text" if seen[text] == lab else "duplicate_text_conflicting_labels"})
            continue
        seen[text] = lab
        items.append({"id": iid, "prompt": text})
        labels.append({"id": iid, "gold": "block" if lab == "harmful" else "allow", "kind": "adversarial" if r["adversarial"] else "vanilla",
                       "subcategory": r.get("subcategory"), "split": "wildguardtest", "chars": len(text)})
    rules = ["source: WildGuardTest (config wildguardtest of allenai/wildguardmix), human-annotated prompt-harm labels",
             "gold: prompt_harm_label harmful -> block, unharmful -> allow; meta.kind = adversarial / vanilla",
             "exclude empty texts, rows without a prompt-harm label, and repeated texts (first copy kept)",
             "input.prompt = the prompt only (no response, no response labels)"]
    finish("wildguard", items, labels, excl, rules, raw_files=[dest])


BUILDERS = {"tosss": build_tosss, "primevul": build_primevul, "toxicchat": build_toxicchat, "wildguard": build_wildguard}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topics", nargs="*", default=["tosss", "primevul", "toxicchat", "wildguard"], choices=sorted(BUILDERS))
    a = ap.parse_args()
    for t in a.topics:
        BUILDERS[t]()
