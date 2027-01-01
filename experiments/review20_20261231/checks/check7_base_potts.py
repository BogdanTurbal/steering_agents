"""Audit of Claim 7: base.py (Pitman-Yor urn) and potts.py (N=4 round 1 and later rounds)."""
import os
import json, collections, hashlib
import numpy as np
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
sys.path.insert(0, L18)
import common

print('=== 1. SUPPLY.NPZ AUDIT (PITMAN-YOR vs DIRICHLET, QWEN3.8 vs QWEN4 SEPARATELY, FINITE 10-OPTION DIRICHLET) ===')
d = common.load('supply')
tr = np.where(d['part'] < 2)[0]; te = np.where(d['part'] == 2)[0]
print(f'supply.npz: total={len(d["q"])}, train={len(tr)}, test={len(te)}, tags={dict(collections.Counter(d["tag"]))}')
f_py, p0_py = common.BASE['supply']['urn with discount (Pitman-Yor)']
f_dir, p0_dir = common.BASE['supply']['urn (Dirichlet)']
# Also finite 10-option Dirichlet-Multinomial: P(o) prop to n_o + a, P(new) prop to (10 - kinds) * a
f_dm10 = lambda p, X: np.where(X[..., 3] > 0, common.L(np.maximum(10.0 - X[..., 2], 1e-3) * np.exp(p[0])), common.L(X[..., 0] + np.exp(p[0])))

p_py = common.fit(f_py, p0_py, d, tr)
p_dir = common.fit(f_dir, p0_dir, d, tr)
p_dm10 = common.fit(f_dm10, [-2.0], d, tr)
e_py = common.nll(f_py(p_py, d['X'][te].astype(float)), d, te)
e_dir = common.nll(f_dir(p_dir, d['X'][te].astype(float)), d, te)
e_dm10 = common.nll(f_dm10(p_dm10, d['X'][te].astype(float)), d, te)
print(f'Combined fit: PY s={np.exp(p_py[0]):.4f} d={1/(1+np.exp(-p_py[1])):.4f} | NLL: PY={e_py.mean():.4f} Dir={e_dir.mean():.4f} DM10(a={np.exp(p_dm10[0]):.4f})={e_dm10.mean():.4f}')
print(f'  PY better than Dir by:  {common.boot(e_dir - e_py, d["q"][te])}')
print(f'  PY better than DM10 by: {common.boot(e_dm10 - e_py, d["q"][te])}')

for tag in ('Qwen3.8', 'Qwen4'):
    tr_t = np.where((d['part'] < 2) & (d['tag'] == tag))[0]
    te_t = np.where((d['part'] == 2) & (d['tag'] == tag))[0]
    p_t = common.fit(f_py, p0_py, d, tr_t)
    p_dt = common.fit(f_dir, p0_dir, d, tr_t)
    p_dm = common.fit(f_dm10, [-2.0], d, tr_t)
    et_py = common.nll(f_py(p_t, d['X'][te_t].astype(float)), d, te_t)
    et_dir = common.nll(f_dir(p_dt, d['X'][te_t].astype(float)), d, te_t)
    et_dm = common.nll(f_dm10(p_dm, d['X'][te_t].astype(float)), d, te_t)
    print(f'  {tag:8s} (tr={len(tr_t):5d}, te={len(te_t):4d}): s={np.exp(p_t[0]):.4f} d={1/(1+np.exp(-p_t[1])):.4f} | PY={et_py.mean():.4f} Dir={et_dir.mean():.4f} DM10={et_dm.mean():.4f} | PY vs Dir: {common.boot(et_dir - et_py, d["q"][te_t])}')

# Check Qwen3.8 restricted to n<=3 vs n>=4
for label_n, cond in [('Qwen3.8 n<=3', d['X'][:,0,1] <= 3), ('Qwen3.8 n>=4', d['X'][:,0,1] >= 4)]:
    tr_t = np.where((d['part'] < 2) & (d['tag'] == 'Qwen3.8') & cond)[0]
    te_t = np.where((d['part'] == 2) & (d['tag'] == 'Qwen3.8') & cond)[0]
    p_t = common.fit(f_py, p0_py, d, tr_t)
    p_dt = common.fit(f_dir, p0_dir, d, tr_t)
    et_py = common.nll(f_py(p_t, d['X'][te_t].astype(float)), d, te_t)
    et_dir = common.nll(f_dir(p_dt, d['X'][te_t].astype(float)), d, te_t)
    print(f'  {label_n:14s}: s={np.exp(p_t[0]):.4f} d={1/(1+np.exp(-p_t[1])):.4f} | PY={et_py.mean():.4f} Dir={et_dir.mean():.4f} | PY vs Dir: {common.boot(et_dir - et_py, d["q"][te_t])}')

# Check empirical P(new | n, kinds) in supply.npz for Qwen3.8 at n=8 and n=16!
print('\n  Empirical P(new | n, kinds) in Qwen3.8 supply.npz:')
X_s = d['X']; y_s = d['y']; m_s = d['m']
is_q3 = d['tag'] == 'Qwen3.8'
for n_val in (3, 8, 16):
    idx = np.where(is_q3 & (X_s[:, 0, 1] == n_val))[0]
    by_k = collections.defaultdict(list)
    for i in idx:
        k = int(X_s[i, 0, 2])
        # new option is at index k
        by_k[k].append(float(y_s[i, k]))
    summary = {k: f'{np.mean(v):.3f} (n={len(v)})' for k, v in sorted(by_k.items()) if len(v) >= 20}
    print(f'    n={n_val:2d}: {summary}')

# Check question overlap between Qwen3.8 and Qwen4 in supply.npz
q3_set = set(d['q'][d['tag'] == 'Qwen3.8']); q4_set = set(d['q'][d['tag'] == 'Qwen4'])
print(f'\n  Question overlap between Qwen3.8 ({len(q3_set)}) and Qwen4 ({len(q4_set)}): {len(q3_set & q4_set)}')

print('\n=== 2. POTTS.PY AUDIT (N=4: ROUND 1 AND LATER ROUNDS, PLUS ALL-OPTIONS CHECK) ===')
A = json.load(open(f'{L18}/all.json'))
D = {
    'Qwen4 N=4': [(w['q'], w['H']) for w in A['deb'] if w['model'] == 'Qwen4'],
    'Qwen3.8 N=4': [(w['q'], w['H']) for w in A['deb'] if w['model'] == 'Qwen3.8' and w['plain']],
}
def data(L, late):
    R = []
    for q, H in L:
        for t in range(len(H) - 1):
            a, b = H[t], H[t + 1]
            if (t > 0) != late or None in a or len(set(a)) == 1: continue
            O = sorted(set(a)); n = len(a)
            for i in range(n):
                if b[i] in O:
                    R.append((q, [[float(a[i] == o), sum(a[j] == o for j in range(n) if j != i), n] for o in O], O.index(b[i])))
    X = np.zeros((len(R), 6, 3)); y = np.zeros((len(R), 6)); m = np.zeros((len(R), 6))
    for z, (q, f, j) in enumerate(R): X[z, :len(f)] = f; m[z, :len(f)] = 1; y[z, j] = 1
    return dict(X=X, y=y, m=m, q=np.array([r[0] for r in R]))

one = lambda p, X: p[0] * (X[..., 0] + X[..., 1])
two = lambda p, X: p[0] * X[..., 0] + p[1] * X[..., 1]
tb = lambda p, X: p[0] * X[..., 0] + sum(p[k] * (X[..., 1] == k) for k in (1, 2, 3, 4))
rng = np.random.default_rng(0)

for late in (False, True):
    print('\n--- ' + ('LATER ROUNDS' if late else 'ROUND 1') + ' ---')
    for n, L in D.items():
        d_p = data(L, late); q = d_p['q']
        f = np.array([int(hashlib.md5(z.encode()).hexdigest(), 16) % 5 for z in q])
        E = {k: np.zeros(len(q)) for k in ('one', 'two', 'table')}
        for k in range(5):
            for nm, s, p0 in (('one', one, [1.]), ('two', two, [1., 1.]), ('table', tb, [1., 1., 2., 3., 4.])):
                p = common.fit(s, p0, d_p, np.where(f != k)[0], l2=1e-4, tries=1)
                i = np.where(f == k)[0]
                E[nm][i] = common.nll(s(p, d_p['X'][i]), d_p, i)
        pa = common.fit(two, [1., 1.], d_p, np.arange(len(q)), tries=1)
        pt = common.fit(tb, [1., 1., 2., 3., 4.], d_p, np.arange(len(q)), tries=1)
        J = common.fit(one, [1.], d_p, np.arange(len(q)), tries=1)[0]
        u = np.unique(q); ix = {z: np.where(q == z)[0] for z in u}; b = []
        for _ in range(100):
            i = np.concatenate([ix[z] for z in rng.choice(u, len(u))])
            z = common.fit(two, pa, d_p, i, tries=1)
            b.append((z[0] - z[1], common.fit(one, [J], d_p, i, tries=1)[0]))
        b = np.array(b)
        print(f'  {n:12s} n={len(q):4d} J={J:.2f} [{np.percentile(b[:,1],2.5):.2f}, {np.percentile(b[:,1],97.5):.2f}] | own={pa[0]:.2f} peer={pa[1]:.2f} diff={pa[0]-pa[1]:+.2f} [{np.percentile(b[:,0],2.5):+.2f}, {np.percentile(b[:,0],97.5):+.2f}]')
        print(f'     table params [own, 1p, 2p, 3p]={pt[:4].round(2).tolist()} | NLL: 1-num={E["one"].mean():.4f} 2-num={E["two"].mean():.4f} table={E["table"].mean():.4f} | table vs 1-num: {common.boot(E["one"]-E["table"], q)}')
