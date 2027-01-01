"""Audit of Claim 3: causal.py, causal2.py, args.py, and q4.py.
Checks:
1. Post-outcome dropping (`s in O and h1 in O`): how many novel switches are dropped in alone vs debate vs votes-only?
2. Re-estimation over the full question option set (all options from data.jsonl, no dropping of valid switches).
3. q4.py line 14 bug (`+ w[2]*g[i]*0`): old vs corrected estimate and held-out NLL.
4. Also check causal.py's keep-own rate for 0-peer agents with and without dropping novel switches.
"""
import os
import json, collections
import numpy as np
from scipy.optimize import minimize
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
sys.path.insert(0, L18)
import common

# Load question options and gold from healthcare data.jsonl
QOPTS = {}; GOLD = {}
for l in open(f'{ROOT}/data/src/healthcare/data.jsonl'):
    x = json.loads(l)
    qid = str(x['id'])
    GOLD[qid] = str(x['gold'])
    inp = x['input']
    opts = None
    for k, v in inp.items():
        if isinstance(v, dict) and 'A' in v:
            opts = sorted(v.keys()); break
        if k.lower() in ('options', 'choices') and isinstance(v, list):
            opts = list('ABCDEFGHIJ'[:len(v)]); break
    QOPTS[qid] = opts

print('Question option counts distribution:', dict(collections.Counter(len(v) for v in QOPTS.values())))

A = json.load(open(f'{L18}/all.json'))

print('\n=== 1. CAUSAL.PY: DROPPED AGENTS AUDIT ===')
tot_agents = 0; kept_orig = 0
s_none = 0; s_outside = 0; h1_none = 0; h1_outside = 0
s_keep_all = {0: [], 1: [], 2: []}; d_keep_all = {0: [], 1: [], 2: []}
s_keep_orig = {0: [], 1: [], 2: []}; d_keep_orig = {0: [], 1: [], 2: []}
R_full = []; R_orig = []
for w in A['firm']:
    if not w['h1'] or len(set(w['l0'])) == 1: continue
    q = w['q']
    O_r0 = sorted(set(w['l0']))
    O_all = sorted(set(QOPTS[q]) | set(O_r0))
    for i in range(4):
        tot_agents += 1
        s_ans, d_ans = w['s'][i], w['h1'][i]
        pe = sum(w['l0'][j] == w['l0'][i] for j in range(4) if j != i)
        if s_ans is None: s_none += 1
        elif s_ans not in O_r0: s_outside += 1
        if d_ans is None: h1_none += 1
        elif d_ans not in O_r0: h1_outside += 1
        if s_ans in O_r0 and d_ans in O_r0:
            kept_orig += 1
            s_keep_orig[pe].append(float(s_ans == w['l0'][i]))
            d_keep_orig[pe].append(float(d_ans == w['l0'][i]))
            R_orig.append((q, [[w['l0'][i]==o, sum(w['l0'][j]==o for j in range(4) if j!=i), o==GOLD[q]] for o in O_r0], O_r0.index(s_ans), O_r0.index(d_ans)))
        if s_ans in O_all and d_ans in O_all:
            s_keep_all[pe].append(float(s_ans == w['l0'][i]))
            d_keep_all[pe].append(float(d_ans == w['l0'][i]))
            R_full.append((q, [[w['l0'][i]==o, sum(w['l0'][j]==o for j in range(4) if j!=i), o==GOLD[q]] for o in O_all], O_all.index(s_ans), O_all.index(d_ans)))

print(f'Total agents in splits with solo+h1: {tot_agents}')
print(f'  solo None: {s_none}, solo switched OUTSIDE O_r0: {s_outside} ({100*s_outside/tot_agents:.2f}%)')
print(f'  deb  None: {h1_none}, deb  switched OUTSIDE O_r0: {h1_outside} ({100*h1_outside/tot_agents:.2f}%)')
print(f'  kept by orig causal.py: {kept_orig}, kept using full options: {len(R_full)}')
for pe in (0, 1, 2):
    print(f'  {pe} peers agree: ORIG alone={np.mean(s_keep_orig[pe]):.3f} (n={len(s_keep_orig[pe])}) deb={np.mean(d_keep_orig[pe]):.3f} | ALL_OPTS alone={np.mean(s_keep_all[pe]):.3f} (n={len(s_keep_all[pe])}) deb={np.mean(d_keep_all[pe]):.3f}')

def fit_cl(R, K, n_boot=200, extra_in_O=False):
    n = len(R); nfeat = len(R[0][1][0])
    X = np.zeros((n, K, nfeat)); m = np.zeros((n, K)); ys = np.zeros((n, K)); yd = np.zeros((n, K))
    q = np.array([r[0] for r in R])
    for z, (_, f, a, b) in enumerate(R):
        X[z, :len(f)] = f; m[z, :len(f)] = 1; ys[z, a] = 1; yd[z, b] = 1
    def _fit(y_arr, idx):
        Xi, mi, yi = X[idx], m[idx], y_arr[idx].argmax(1)
        def fn(p):
            u = np.where(mi > 0, Xi @ p, -1e9)
            u = u - u.max(1, keepdims=True)
            e = np.exp(u); s = e.sum(1); P = e / s[:, None]; r = np.arange(len(idx))
            return -(u[r, yi] - np.log(s)).mean() + 1e-4 * (p @ p), -(Xi[r, yi] - (P[..., None] * Xi).sum(1)).mean(0) + 2e-4 * p
        return minimize(fn, np.zeros(nfeat), jac=True, method='BFGS').x
    al = np.arange(n)
    ps, pd = _fit(ys, al), _fit(yd, al)
    u = np.unique(q); ix = {z: np.where(q == z)[0] for z in u}; rng = np.random.default_rng(0)
    B = []
    for _ in range(n_boot):
        i = np.concatenate([ix[z] for z in rng.choice(u, len(u))])
        B.append(np.r_[_fit(ys, i), _fit(yd, i)])
    B = np.array(B)
    return ps, pd, B

for label, R_use, K in [('ORIG (restricted to O_r0, drops novel switches)', R_orig, 4),
                        ('FULL OPTIONS (all A..J in question, no outcome-based dropping)', R_full, 12)]:
    ps, pd, B = fit_cl(R_use, K, n_boot=200)
    c = lambda b: '[%.2f, %.2f]' % tuple(np.percentile(b, [2.5, 97.5]))
    print(f'\n  --- {label} (n={len(R_use)}) ---')
    for k, nm in enumerate(('own answer', 'each peer', 'right answer')):
        print(f'    {nm:13s} alone {ps[k]:.2f} {c(B[:,k])} | debate {pd[k]:.2f} {c(B[:,3+k])} | diff {pd[k]-ps[k]:+.2f} {c(B[:,3+k]-B[:,k])}')
    print(f'    share alone/debate: {100*ps[1]/pd[1]:.0f}% {c(100*B[:,1]/B[:,4])}')

# Also test FULL OPTIONS with an explicit indicator `any_peer_proposed` (o in O_r0, i.e., peers>=1 or own) or `in_r0`!
# Wait: in debate, an agent SEES which options are in O_r0 (peers >= 1), so options with 0 peers are unseen in debate,
# whereas in ALONE, options with 0 peers vs >=1 peers are BOTH unseen (only own is seen)!
# Wait: if we add `in_O`? No, `peers > 0` already marks options held by peers! Wait: let's check nonlinear peer effect (1, 2, 3 vs 0) over ALL options!
R_full_nl = []
for w in A['firm']:
    if not w['h1'] or len(set(w['l0'])) == 1: continue
    q = w['q']; O_all = sorted(set(QOPTS[q]) | set(w['l0']))
    for i in range(4):
        s_ans, d_ans = w['s'][i], w['h1'][i]
        if s_ans in O_all and d_ans in O_all:
            R_full_nl.append((q, [
                [w['l0'][i]==o, sum(w['l0'][j]==o for j in range(4) if j!=i)==1,
                 sum(w['l0'][j]==o for j in range(4) if j!=i)==2,
                 sum(w['l0'][j]==o for j in range(4) if j!=i)==3, o==GOLD[q]]
                for o in O_all], O_all.index(s_ans), O_all.index(d_ans)))
ps_nl, pd_nl, B_nl = fit_cl(R_full_nl, 12, n_boot=100)
print('\n  --- FULL OPTIONS nonlinear peer counts (own, 1peer, 2peers, 3peers, right) ---')
for k, nm in enumerate(('own', '1 peer', '2 peers', '3 peers', 'right')):
    print(f'    {nm:8s} alone={ps_nl[k]:+.2f} | debate={pd_nl[k]:+.2f} | diff={pd_nl[k]-ps_nl[k]:+.2f}')

print('\n=== 2. ARGS.PY: DROPPED AGENTS & FULL OPTIONS CHECK ===')
E = f'{ROOT}/experiments/'
def load(*f):
    d = {}
    for p in f:
        for l in open(E + p): r = json.loads(l); d[r['key']] = (r.get('parsed') or {}).get('label')
    return d
b = 'split155_20261230/'
r0 = load('recognition_qwen4_20261230/records.jsonl')
lab = load(b + 'labels.jsonl')
N = {**r0, **load(b + 'debate.jsonl', b + 'solo.jsonl')}
R_arg_orig = []; R_arg_full = []; tot_a = 0; l_out = 0; d_out = 0; l_none = 0; d_none = 0
for q in sorted({k.split('|')[1] for k in N if k.startswith('r0|')}):
    a = [N.get(f'r0|{q}|a{i}') for i in range(1, 5)]
    if None in a or len(set(a)) == 1: continue
    O_r0 = sorted(set(a)); O_all = sorted(set(QOPTS[q]) | set(O_r0))
    for i in range(4):
        tot_a += 1
        d = N.get(f'{q}#t0|2|rev:debate|a{i+1}'); lv = lab.get(f'{q}#t0|2|rev:labels|a{i+1}')
        if lv is None: l_none += 1
        elif lv not in O_r0: l_out += 1
        if d is None: d_none += 1
        elif d not in O_r0: d_out += 1
        if d in O_r0 and lv in O_r0:
            R_arg_orig.append((q, [[a[i]==o, sum(a[j]==o for j in range(4) if j!=i), o==GOLD[q]] for o in O_r0], O_r0.index(lv), O_r0.index(d)))
        if d in O_all and lv in O_all:
            R_arg_full.append((q, [[a[i]==o, sum(a[j]==o for j in range(4) if j!=i), o==GOLD[q]] for o in O_all], O_all.index(lv), O_all.index(d)))
print(f'args.py: tot={tot_a}, labels_none={l_none}, labels_out={l_out}, deb_none={d_none}, deb_out={d_out}')
for label, R_use, K in [('ORIG args.py (O_r0)', R_arg_orig, 4), ('FULL OPTIONS args.py', R_arg_full, 12)]:
    ps, pd, B = fit_cl(R_use, K, n_boot=200)
    c = lambda b: '[%+.2f, %+.2f]' % tuple(np.percentile(b, [2.5, 97.5]))
    print(f'  {label} (n={len(R_use)}):')
    for k, nm in enumerate(('own answer', 'each peer', 'right answer')):
        print(f'    {nm:13s} votes_only {ps[k]:.2f} | with_args {pd[k]:.2f} | effect {pd[k]-ps[k]:+.2f} {c(B[:,3+k]-B[:,k])}')

print('\n=== 3. Q4.PY LINE 14 BUG CHECK (+w[2]*g[i]*0) ===')
row = []
for q in sorted({k.split('|')[1] for k in r0 if k.startswith('r0|')}):
    a = [N.get(f'r0|{q}|a{i}') for i in range(1, 5)]
    if None in a or len(set(a)) == 1: continue
    O = sorted(set(a))
    for i in range(4):
        for arg, src, ph in ((1, N, 'rev:debate'), (0, lab, 'rev:labels')):
            d = src.get(f'{q}#t0|2|{ph}|a{i+1}')
            if d in O:
                row.append((q, arg, a[i]==GOLD[q], [[a[i]==o, sum(a[j]==o for j in range(4) if j!=i), o==GOLD[q]] for o in O], O.index(d)))
n = len(row); X = np.zeros((n, 4, 3)); M = np.zeros((n, 4)); y = np.array([r[4] for r in row])
AA = np.array([r[1] for r in row]); rt = np.array([r[2] for r in row]); q = np.array([r[0] for r in row])
for z, r in enumerate(row): X[z, :len(r[3])] = r[3]; M[z, :len(r[3])] = 1
a_col = AA[:, None]; o, p, g = X[..., 0], X[..., 1], X[..., 2]
def nl(u, yy, MM):
    u = np.where(MM > 0, u, -1e9); u = u - u.max(1, keepdims=True)
    return -(u[np.arange(len(yy)), yy] - np.log(np.exp(u).sum(1)))
mods = {
    'own-only': (4, lambda w, i: (w[0] + w[3]*a_col[i])*o[i] + w[1]*p[i] + w[2]*g[i]),
    'BUGGY right-holder (*0)': (6, lambda w, i: (w[0] + w[3]*a_col[i] + (w[4] + w[5]*a_col[i])*rt[i][:, None])*o[i] + w[1]*p[i] + w[2]*g[i]*0),
    'FIXED right-holder (w[2]*g)': (6, lambda w, i: (w[0] + w[3]*a_col[i] + (w[4] + w[5]*a_col[i])*rt[i][:, None])*o[i] + w[1]*p[i] + w[2]*g[i]),
}
rng = np.random.default_rng(0); u = np.unique(q); ro = {z: np.where(q == z)[0] for z in u}
fo = dict(zip(u, rng.permutation(len(u)) % 10)); f = np.array([fo[z] for z in q]); al = np.arange(n)
def fitq(k, i, w0=None):
    d, fn = mods[k]
    return minimize(lambda w: nl(fn(w, i), y[i], M[i]).mean() + .001*(w @ w),
                    np.r_[2, 1, .5, np.zeros(d - 3)] if w0 is None else w0, method='BFGS').x
for k in mods:
    W = fitq(k, al)
    L = np.zeros(n)
    for h in range(10):
        L[f == h] = nl(mods[k][1](fitq(k, np.where(f != h)[0], W), np.where(f == h)[0]), y[f == h], M[f == h])
    if len(W) == 6:
        B = np.array([fitq(k, np.concatenate([ro[z] for z in rng.choice(u, len(u))]), W) for _ in range(150)])
        ci5 = '[%+.2f, %+.2f]' % tuple(np.percentile(B[:, 5], [2.5, 97.5]))
        print(f'  {k:28s} weights={W.round(2).tolist()} held-out={L.mean():.4f} arg*right={W[5]:+.2f} {ci5}')
    else:
        print(f'  {k:28s} weights={W.round(2).tolist()} held-out={L.mean():.4f}')
