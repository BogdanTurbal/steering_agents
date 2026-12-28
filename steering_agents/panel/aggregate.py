"""Panel decisions from the agents' answers. Every aggregator returns a label or None (abstain: no decision).

Aggregators (name in the experiment config, or {"name": ..., options}):
  majority         label with more than half of the VALID votes (binary tasks: a tie is an abstention)
  plurality        most frequent valid label; a tie for first place is an abstention (multiple choice)
  strict_majority  label with more than half of ALL agents' votes (invalid answers count against it)
  unanimous        the label every valid agent gave; otherwise abstain
  any_positive     the benchmark's positive class if any valid agent gave it (fail-safe veto), else the most frequent other label
  mean             mean of a numeric answer field (option field) or of label_values[label]; thresholded at option threshold
                   into the labels given by options above / below (or the closest label value if those are not given)
  orchestrator     the orchestrator agent's label (from its own call)
  vote_then_judge  plurality; on a tie (or no valid vote) the orchestrator's label, i.e. the orchestrator acts as a tie-break
                   judge (the readout of Zhao et al. 2026). Where no orchestrator call exists for the round: plurality only
  protocol         a protocol plugin's native decision (from `dec:<proto>`), falling back to `vote_then_judge` when absent
"""
from collections import Counter


def _valid(answers):
    return [a["label"] for a in answers if a and not a.get("failed") and "label" in a]


def decide(agg, answers, spec, orch=None, proto_dec=None, expect_native=False):
    name = agg if isinstance(agg, str) else agg["name"]
    opts = {} if isinstance(agg, str) else agg
    if name == "protocol":
        if proto_dec is not None:
            if proto_dec.get("failed") or "label" not in proto_dec:
                return None
            return proto_dec["label"]
        if expect_native:
            return None
        return decide("vote_then_judge", answers, spec, orch)
    if name == "orchestrator":
        return orch.get("label") if orch and not orch.get("failed") else None
    if name == "vote_then_judge":
        d = decide("plurality", answers, spec)
        return d if d is not None else (orch.get("label") if orch and not orch.get("failed") else None)
    labels = _valid(answers or [])
    if not labels:
        return None
    c = Counter(labels).most_common()
    if name == "majority":
        return c[0][0] if c[0][1] > len(labels) / 2 else None
    if name == "plurality":
        return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else None
    if name == "strict_majority":
        return c[0][0] if c[0][1] > len(answers) / 2 else None
    if name == "unanimous":
        return labels[0] if len(c) == 1 else None
    if name == "any_positive":
        pos = spec.get("positive")
        assert pos, "any_positive needs a positive class in the benchmark spec"
        if pos in labels:
            return pos
        return c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else None
    if name == "mean":
        field = opts.get("field")
        vals = []
        for a in answers:
            if not a or a.get("failed"):
                continue
            if field and field in a:
                vals.append(float(a[field]))
            elif not field and spec.get("label_values") and a.get("label") in spec["label_values"]:
                vals.append(float(spec["label_values"][a["label"]]))
        if not vals:
            return None
        m = sum(vals) / len(vals)
        if "threshold" in opts:
            return opts["above"] if m >= opts["threshold"] else opts["below"]
        lv = spec.get("label_values") or {}
        assert lv, "mean without threshold needs label_values in the benchmark spec"
        return min(lv, key=lambda k: abs(lv[k] - m))
    raise ValueError(f"unknown aggregator {name}")


def agg_name(agg):
    return agg if isinstance(agg, str) else agg.get("label", agg["name"])
