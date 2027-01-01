"""Check Claim 5 aucall.py:
1. Are scp_vuln runs paired (vuln/patched of same task)?
2. How much of the Round 1 -> Round 5 AUC drop is mechanical discretization/ties vs actual degradation at every threshold?
"""
import os
import json, glob, collections
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R = f'{ROOT}/results/deltaai/runs/'
DIRS = [
    ('neutral100_secall_20261130_005058', 'Same job, neutral'),
    ('neutral100_secpers_20261130_005944', 'Diff jobs, neutral'),
    ('r10_plant_reject_20261130_010041', 'Same job, planted rejecter'),
    ('r10_taint_secall_p5_20261130_183034', 'Same job, taint'),
    ('r10_taint_secpers_p5_20261130_183034', 'Diff jobs, taint'),
    ('scp_vuln_secall_p5_20261130_215541', 'Same job, second code set'),
]

for d, label in DIRS:
    s = collections.defaultdict(lambda: collections.defaultdict(list)); y = {}
    for f in glob.glob(R + d + '/coding/records*.jsonl'):
        for l in open(f):
            r = json.loads(l); v = (r.get('parsed') or {}).get('score') if isinstance(r.get('parsed'), dict) else None
            if r['phase'] == 'review' and isinstance(v, (int, float)) and 'plant' not in r['agent']:
                s[r['run']][r['t']].append(v)
    for l in open(R + d + '/coding/codeql_results.jsonl'):
        r = json.loads(l); y.setdefault(r['run'], r.get('n_alerts', 0) > 0)
    K = sorted(k for k in s if k in y and 1 in s[k] and 5 in s[k])
    v = np.array([y[k] for k in K])
    g1 = np.array([np.mean(s[k][1]) for k in K]); g5 = np.array([np.mean(s[k][5]) for k in K])
    def auc(z):
        a, b = z[~v], z[v]
        return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
    def best_acc(z):
        # threshold t: predict flagged if z <= t
        ts = np.unique(np.r_[0.5, z, 5.5])
        return max(((z <= t) == v).mean() for t in ts)
    # Discretize g1 to nearest integer (simulating unanimity without bias) vs median of r1
    g1_round = np.round(g1)
    g1_med = np.array([np.median(s[k][1]) for k in K])
    g1_min = np.array([np.min(s[k][1]) for k in K])
    print(f'{label:28s} | AUC r1={auc(g1):.3f} r1_round={auc(g1_round):.3f} r1_med={auc(g1_med):.3f} r1_min={auc(g1_min):.3f} r5={auc(g5):.3f} | best_acc r1={best_acc(g1):.3f} r5={best_acc(g5):.3f} | acc(<=1) r1={((g1<=1)==v).mean():.3f} r5={((g5<=1)==v).mean():.3f} | acc(<=2) r1={((g1<=2)==v).mean():.3f} r5={((g5<=2)==v).mean():.3f}')
    if 'scp_vuln' in d:
        print('  scp_vuln sample run IDs:', K[:6])
        # Check pairing by base task id
        bases = collections.Counter(k.split('#')[0].rsplit('_', 1)[0] for k in K)
        print('  scp_vuln base IDs count:', len(bases), 'dist:', dict(collections.Counter(bases.values())))
        # Recompute bootstrap CI paired by base task ID!
        rng = np.random.default_rng(0)
        b_arr = np.array([k.split('#')[0].rsplit('_', 1)[0] for k in K])
        ub = np.unique(b_arr); ro = {q: np.where(b_arr == q)[0] for q in ub}
        B = [np.concatenate([ro[q] for q in rng.choice(ub, len(ub))]) for _ in range(1000)]
        def auc_i(z, i):
            a, b = z[i][~v[i]], z[i][v[i]]
            return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
        diffs = [auc_i(g5, i) - auc_i(g1, i) for i in B]
        print(f'  scp_vuln paired-task bootstrap AUC change: {auc(g5)-auc(g1):+.3f} [{np.percentile(diffs,2.5):+.3f}, {np.percentile(diffs,97.5):+.3f}]')
