"""General multi-agent panels on benchmarks with a concrete answer (multiple choice, binary flags, ...).

N agents answer an item independently (round 0), then revise their answer for R rounds under one or more protocols (debate:
they see the peers' previous answers; independent: only their own), and the panel's answer is formed by an aggregator
(majority, plurality, unanimity, fail-safe veto, mean of a numeric field, or an orchestrator agent). Everything is set in
two YAML files: a benchmark spec (configs/benchmarks/) and an experiment config (configs/panel/). See docs/panel_benchmarks.md.
"""
