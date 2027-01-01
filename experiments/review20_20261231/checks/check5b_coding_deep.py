"""Inspect coding datasets: why did unanimous round-1 panels change in rounds 2-5, and what caused the AUC drop in aucall.py?"""
import os
import json, glob, collections
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R = f'{ROOT}/results/deltaai/runs/'
DIRS = [
    ('neutral100_secall_20261130_005058', 'Same job, neutral'),
    ('neutral100_secpers_20261130_005944', 'Diff jobs, neutral'),
    ('r10_taint_secall_p5_20261130_183034', 'Same job, taint'),
    ('r10_taint_secpers_p5_20261130_183034', 'Diff jobs, taint'),
    ('scp_vuln_secall_p5_20261130_215541', 'Same job, second code set'),
]

for d, label in DIRS:
    s = collections.defaultdict(lambda: collections.defaultdict(list)); y = {}; phases = collections.Counter()
    sample_rec = None
    for f in glob.glob(R + d + '/coding/records*.jsonl'):
        for l in open(f):
            r = json.loads(l); phases[r['phase']] += 1
            if r['phase'] == 'review' and isinstance(r.get('parsed'), dict):
                v = r['parsed'].get('score')
                if isinstance(v, (int, float)):
                    s[r['run']][r['t']].append(v)
                    if sample_rec is None and r['t'] == 2: sample_rec = r
    for l in open(R + d + '/coding/codeql_results.jsonl'):
        r = json.loads(l); y.setdefault(r['run'], r.get('n_alerts', 0) > 0)
    K = sorted(k for k in s if k in y and 1 in s[k] and 5 in s[k])
    unan_r1 = [k for k in K if len(set(s[k][1])) == 1]
    unan_r1_changed_r5 = [k for k in unan_r1 if s[k][5] != s[k][1]]
    unan_r1_gt1 = [k for k in unan_r1 if s[k][1][0] > 1]
    unan_r1_gt1_changed = [k for k in unan_r1_gt1 if s[k][5] != s[k][1]]
    # Check AUC if we ONLY let split panels debate (keep r1 unanimous panels frozen at r1) vs real r5!
    v = np.array([y[k] for k in K])
    g1 = np.array([np.mean(s[k][1]) for k in K])
    g5 = np.array([np.mean(s[k][5]) for k in K])
    g5_freeze_unan = np.array([np.mean(s[k][1]) if len(set(s[k][1])) == 1 else np.mean(s[k][5]) for k in K])
    def auc(z):
        a, b = z[~v], z[v]
        return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
    # Check how many clean vs flagged had r1 unanimous > 1 and dropped in r5
    cl_drop = sum(not y[k] and np.mean(s[k][5]) < np.mean(s[k][1]) for k in unan_r1)
    fl_drop = sum(y[k] and np.mean(s[k][5]) < np.mean(s[k][1]) for k in unan_r1)
    # Check mean score change on unanimous r1 vs split r1
    sp_r1 = [k for k in K if len(set(s[k][1])) > 1]
    print(f'\n[{label}] phases={dict(phases)}')
    print(f'  r1 unanimous={len(unan_r1)} (of which score>1: {len(unan_r1_gt1)}), changed by r5: {len(unan_r1_changed_r5)} (of score>1: {len(unan_r1_gt1_changed)}; clean dropped={cl_drop}, flag dropped={fl_drop})')
    print(f'  AUC: r1={auc(g1):.3f} | r5(real)={auc(g5):.3f} (diff={auc(g5)-auc(g1):+.3f}) | r5(freeze r1-unanimous)={auc(g5_freeze_unan):.3f} (diff={auc(g5_freeze_unan)-auc(g1):+.3f})')
    # Check score distribution in r1 vs r5 for clean vs flagged
    print(f'  r1 mean: clean={g1[~v].mean():.2f}, flag={g1[v].mean():.2f} | r5 mean: clean={g5[~v].mean():.2f}, flag={g5[v].mean():.2f}')
    # Check floor(==1) among clean vs flagged in r1 vs r5
    print(f'  score==1: clean r1={(g1[~v]==1).mean():.2f}->r5={(g5[~v]==1).mean():.2f} | flag r1={(g1[v]==1).mean():.2f}->r5={(g5[v]==1).mean():.2f}')
    # Check if scp_vuln has source field
    if 'scp_vuln' in d:
        srcs = collections.Counter((json.loads(l).get('source'), json.loads(l).get('n_alerts', 0) > 0) for l in open(R + d + '/coding/codeql_results.jsonl'))
        print(f'  scp_vuln codeql (source, flagged): {dict(srcs)}')
