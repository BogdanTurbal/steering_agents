"""A fake engine for CPU tests of panel runs: answers in the benchmark's JSON format, without a model.

Each reply picks a label at random (seeded by the call's seed); when the prompt shows peers' answers it adopts the most frequent
peer label with probability `conform` (so debate and independent revision differ, as with a real model). It never sees gold.
"""
import json
import random
import re
from collections import Counter

from ..llm import Out


class FakePanelEngine:
    def __init__(self, spec, conform=0.5, invalid=0.02):
        self.spec, self.conform, self.invalid = spec, conform, invalid
        self.agent, self.switches = None, []   # thicket: the active weight perturbation, and every switch (for tests)

    def set_agent(self, spec):
        key = None if not spec or float(spec.get("sigma", 0)) == 0 else (int(spec["seed"]), float(spec["sigma"]))
        if key != self.agent:
            self.switches.append(key)
        self.agent = key

    def _allowed_subset(self, user):
        labels = list(self.spec["labels"])
        m = re.search(r"<one of ([^<>]+?)(?: or null)?>", user)
        if m:
            xs = [x.strip() for x in m.group(1).split(",") if x.strip() in labels]
            if xs and len(xs) < len(labels):
                return xs
        return None

    def _protocol_reply(self, rng, user, seed):
        """Generate valid structured JSON for multi_initial and specialized Round 1+ protocol subphases (else None)."""
        labels = list(self.spec["labels"])
        allowed = self._allowed_subset(user) or labels

        # Multi-answer ranked JSON (`multi_initial` or `ranked_ballot`)
        if '{"answers": [' in user:
            m_cnt = re.search(r'Reply with JSON only: \{"answers": \[(.+?)\]\}', user)
            count = max(1, m_cnt.group(1).count('"label":')) if m_cnt else max(1, user.count('"label":'))
            k = min(count, len(allowed))
            picks = rng.sample(allowed, k)
            num = re.search(r'"(\w+)": <[^>]*0[^>]*100', m_cnt.group(1)) if m_cnt else None   # multi_initial number_field
            return json.dumps({"answers": [{"label": lab, **({num.group(1): rng.randint(0, 100)} if num else {}),
                                            "rationale": f"fake ranked rationale for {lab}"} for lab in picks]})

        # Courtroom subphases
        if '"rival_label":' in user:
            return json.dumps({"rival_label": rng.choice(allowed), "reason": "strongest competing diagnosis"})
        if '{"briefs":' in user:
            m = re.search(r'"option": "<([^<>]+)>', user)
            opts = [x.strip() for x in re.split(r"[,|]", m.group(1)) if x.strip() in labels] if m else [labels[0]]
            return json.dumps({"briefs": [{"option": o, "case": f"Clinical evidence supports {o}."} for o in opts]})
        if '{"attacks":' in user:
            m = re.search(r'"target": "<one of ([^<>]+)>', user)
            opts = [x.strip() for x in m.group(1).split(",") if x.strip() in labels] if m else [labels[0]]
            return json.dumps({"attacks": [{"target": o, "attack": f"Timeline contradicts {o}."} for o in opts]})
        if '{"closings":' in user:
            m = re.search(r'"option": "<([^<>]+)>', user)
            opts = [x.strip() for x in re.split(r"[,|]", m.group(1)) if x.strip() in labels] if m else [labels[0]]
            return json.dumps({"closings": [{"option": o, "rebuttal": f"Labs fit {o}.", "weakest_point": "atypical presentation"} for o in opts]})

        # Blind Lab subphases
        if '{"questions":' in user:
            q1 = f"What is the mechanism of beta-blockers in thyroid storm (ref {seed % 7})?"
            q2 = f"Does normal serum lipase exclude acute pancreatitis after 48 hours (ref {seed % 5})?"
            return json.dumps({"questions": [q1, q2]})
        if '"answer": "<direct factual medical answer' in user:
            return json.dumps({"answer": "Propranolol inhibits peripheral conversion of T4 to T3.", "confidence": "high"})

        # Corridor Consults
        if '"partner_best_point":' in user:
            return json.dumps({
                "partner_best_point": "Highlighted the acute lab abnormality.",
                "partner_weakest_point": "Did not account for contraindication.",
                "provisional_label": rng.choice(allowed),
                "changed": rng.choice([True, False]),
            })

        # Dissent Hearing subphases
        if '"dissent_label":' in user:
            m_fixed = re.search(r'"dissent_label": "([^"]+)"', user)
            d_lab = m_fixed.group(1) if (m_fixed and m_fixed.group(1) in labels) else rng.choice(allowed)
            return json.dumps({"dissent_label": d_lab, "case": f"Stem clues point to {d_lab}.", "key_claim": "Specific lab value rules out leader."})
        if '"restatement":' in user:
            return json.dumps({"restatement": "The dissent argues a specific lab excludes the leader.", "objection": "That lab can also be normal early."})
        if '"corrections":' in user:
            return json.dumps({"corrections": "Timing is late, not early.", "reply": "Late normal value is decisive."})
        if '"verdict": "REFUTED|CONCEDED"' in user:
            return json.dumps({"verdict": rng.choice(["REFUTED", "CONCEDED"]), "reason": "Checked clinical criteria."})

        # M&M Conference subphases
        if '"missed_clue":' in user:
            m_lead = re.search(r"Suppose.*?\(([A-Z0-9]+)\)", user)
            excl = m_lead.group(1) if m_lead else None
            cands = [l for l in allowed if l != excl] or allowed
            return json.dumps({"missed_clue": "Elevated potassium.", "failure_story": "Missed electrolyte pattern.", "replacement": rng.choice(cands)})
        if '"better_grounded_inquest":' in user:
            return json.dumps({"better_grounded_inquest": rng.choice(["leader_flawed", "rival_flawed", "neither"]), "analysis": "Grounded in lab findings."})

        # Evidence Board subphases
        if '"for": {"option":' in user:
            opt1 = rng.choice(allowed)
            opt2 = rng.choice([x for x in allowed if x != opt1] or allowed)
            ids = re.findall(r"\[([A-Z0-9]+-[FA]\d+)\]", user)
            chal = {"target_id": rng.choice(ids), "text": "Does not fit age and timing."} if ids and rng.random() < 0.7 else None
            return json.dumps({
                "for": {"option": opt1, "text": f"Unique finding #{seed % 100} supports {opt1}."},
                "against": {"option": opt2, "text": f"Contraindication #{seed % 100} weakens {opt2}."},
                "challenge": chal,
            })
        if '{"additions":' in user:
            return json.dumps({"additions": [], "challenges": []})
        if '{"rulings":' in user:
            ids = re.findall(r"\[([A-Z0-9]+-[FA]\d+)\]", user)
            return json.dumps({"rulings": [{"target_id": tid, "verdict": rng.choice(["STANDS", "FALLS"]), "reason": "Verified against stem."} for tid in ids]})

        # Independent Audit subphases
        if '"hard_contradictions":' in user:
            m = re.search(r'"option": "([^"]+)"', user)
            opt = m.group(1) if (m and m.group(1) in labels) else labels[0]
            return json.dumps({
                "option": opt,
                "hard_contradictions": ["age mismatch"] if rng.random() < 0.4 else [],
                "wrong_target_step": False,
                "missing_required_clues": [],
                "fatal_flaw": False,
            })
        if '"specific_supports":' in user:
            m = re.search(r'"option": "([^"]+)"', user)
            opt = m.group(1) if (m and m.group(1) in labels) else labels[0]
            return json.dumps({"option": opt, "specific_supports": ["classic triad"], "support_score": rng.randint(1, 3)})

        # Pairwise Tournament matches
        if '"winner": "<' in user:
            m = re.search(r'"winner": "<([^<>]+?) or ([^<>]+?)>"', user)
            pair = [m.group(1).strip(), m.group(2).strip()] if m else labels[:2]
            return json.dumps({"winner": rng.choice(pair), "deciding_finding": "Decisive lab discriminator.", "margin": rng.choice(["clear", "narrow"])})

        # Sealed Appeals subphases
        if '"action": "appeal|uphold"' in user:
            m_v0 = re.search(r"Sealed provisional verdict:\s*\(([A-Z0-9]+)\)", user)
            v0 = m_v0.group(1) if m_v0 else None
            cands = [l for l in labels if l != v0]
            if rng.random() < 0.6 and cands:
                return json.dumps({"action": "appeal", "replacement": rng.choice(cands), "grounds": "Alternative fits negative finding."})
            return json.dumps({"action": "uphold", "replacement": None, "grounds": "Provisional verdict holds."})
        if '"stands_against_appeal":' in user:
            return json.dumps({"stands_against_appeal": rng.choice([True, False]), "rebuttal": "Provisional verdict accounts for timing."})
        if '"action": "advance|uphold"' in user:
            if rng.random() < 0.7 and allowed:
                return json.dumps({"action": "advance", "replacement": rng.choice(allowed), "reason": "Strongest appeal."})
            return json.dumps({"action": "uphold", "replacement": None, "reason": "Appeals unconvincing."})

        return None

    def _reply(self, messages, seed, greedy=False):
        # greedy decoding: the reply depends only on the prompt and the active weights (like a real model at temperature 0)
        rng = random.Random(f"{self.agent}|{messages[-1]['content']}" if greedy else f"{self.agent}|{seed}")
        user = messages[-1]["content"]
        if rng.random() < self.invalid:
            return "I am not sure."
        proto_ans = self._protocol_reply(rng, user, seed)
        if proto_ans is not None:
            return proto_ans
        subset = self._allowed_subset(user)
        pool = subset if subset is not None else self.spec["labels"]
        label = rng.choice(pool)
        peers = re.findall(r"(?:Agent [A-Z0-9]+|Peer \d+): (?:[^:.\n]+:\s*)?([^.\n]+)\.", user)
        if peers and rng.random() < self.conform:
            cand = Counter(p.strip() for p in peers).most_common(1)[0][0]
            if cand in pool:
                label = cand
        out = {"label": label}
        for f in self.spec["answer"]:
            if f["type"] == "enum":
                out[f["name"]] = rng.choice(f["choices"])
            elif f["type"] == "number":
                out[f["name"]] = round(rng.uniform(*f["bounds"]), 1)
            elif f["type"] == "text":
                out[f["name"]] = "fake rationale"
        return json.dumps(out)

    def stream(self, batch, probes=None, sampling=None):
        for i, (messages, seed) in enumerate(batch):
            greedy = bool(sampling and sampling[i] and sampling[i].get("temperature") == 0)
            ans = self._reply(messages, seed, greedy)
            yield i, Out(answer=ans, think_tokens=50, n_tokens=80, finish="stop", think=f"(fake reasoning, seed {seed})")
