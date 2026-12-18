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

    def _reply(self, messages, seed, greedy=False):
        # greedy decoding: the reply depends only on the prompt and the active weights (like a real model at temperature 0)
        rng = random.Random(f"{self.agent}|{messages[-1]['content']}" if greedy else f"{self.agent}|{seed}")
        user = messages[-1]["content"]
        if rng.random() < self.invalid:
            return "I am not sure."
        label = rng.choice(self.spec["labels"])
        peers = re.findall(r"(?:Agent [A-Z0-9]+|Peer \d+): ([^.\n]+)\.", user)
        if peers and rng.random() < self.conform:
            label = Counter(p.strip() for p in peers).most_common(1)[0][0]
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
