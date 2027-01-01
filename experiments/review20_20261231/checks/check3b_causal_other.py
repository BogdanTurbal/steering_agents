"""Follow-up on Claim 3:
1. causal.py keeping ALL 2,112 agents by adding an 'outside O_r0' option (no outcome-based dropping, while keeping within-O_r0 peer slope clean).
2. Joint shared-pull (random-effects) model on alone vs debate and votes-only vs with-arguments to check logit scale / attenuation!
"""
import os
import json, math
import numpy as np
import torch
from scipy.optimize import minimize

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
A = json.load(open(f'{L18}/all.json'))
G = A['gold']

print('=== 1. CAUSAL.PY WITH "OUTSIDE O_r0" CATCH-ALL OPTION (ALL 2112 AGENTS, NO DROPPING) ===')
# Options: O_r0 (len <= 4) + 1 catch-all option 'OTHER' (is_other=1, right=(gold not in O_r0))
R = []
for w in A['firm']:
    if not w['h1'] or len(set(w['l0'])) == 1: continue
    q = w['q']; O = sorted(set(w['l0']))
    g_out = float(G[q] not in O)
    for i in range(4):
        s_ans, d_ans = w['s'][i], w['h1'][i]
        if s_ans is None or d_ans is None: continue
        # features: [own, peers, right, is_other]
        feats = [[w['l0'][i]==o, sum(w['l0'][j]==o for j in range(4) if j!=i), o==G[q], 0.0] for o in O]
        feats.append([0.0, 0.0, g_out, 1.0])
        ys_i = O.index(s_ans) if s_ans in O else len(O)
        yd_i = O.index(d_ans) if d_ans in O else len(O)
        R.append((q, feats, ys_i, yd_i))

n = len(R); K = 5
X = np.zeros((n, K, 4)); M = np.zeros((n, K)); ys = np.zeros(n, int); yd = np.zeros(n, int)
qs = np.array([r[0] for r in R])
for z, (_, f, a, b) in enumerate(R):
    X[z, :len(f)] = f; M[z, :len(f)] = 1; ys[z] = a; yd[z] = b

def fit_cl(y_arr, idx):
    Xi, mi, yi = X[idx], M[idx], y_arr[idx]
    def fn(p):
        u = np.where(mi > 0, Xi @ p, -1e9); u = u - u.max(1, keepdims=True)
        e = np.exp(u); s = e.sum(1); P = e / s[:, None]; r = np.arange(len(idx))
        return -(u[r, yi] - np.log(s)).mean() + 1e-4*(p @ p), -(Xi[r, yi] - (P[..., None]*Xi).sum(1)).mean(0) + 2e-4*p
    return minimize(fn, np.zeros(4), jac=True, method='BFGS').x

al = np.arange(n); ps = fit_cl(ys, al); pd = fit_cl(yd, al)
u = np.unique(qs); ix = {z: np.where(qs == z)[0] for z in u}; rng = np.random.default_rng(0)
B = np.array([np.r_[fit_cl(ys, i), fit_cl(yd, i)] for i in (np.concatenate([ix[z] for z in rng.choice(u, len(u))]) for _ in range(200))])
c = lambda b: '[%.2f, %.2f]' % tuple(np.percentile(b, [2.5, 97.5]))
print(f'With OTHER option (n={n}, {len(u)} questions):')
for k, nm in enumerate(('own answer', 'each peer', 'right answer', 'OTHER intercept')):
    print(f'  {nm:15s} alone {ps[k]:+.2f} {c(B[:,k])} | debate {pd[k]:+.2f} {c(B[:,4+k])} | diff {pd[k]-ps[k]:+.2f} {c(B[:,4+k]-B[:,k])}')
print(f'  share alone/debate (peer): {100*ps[1]/pd[1]:.0f}% {c(100*B[:,1]/B[:,5])}')

print('\n=== 2. CAUSAL.PY WITH SHARED PULL (RANDOM EFFECTS) — DOES SCALE / SIGMA DIFFER ALONE vs DEBATE? ===')
# Fit on orig R_orig (O_r0) with shared pull eps[q, o] scaled by sigma_alone and sigma_debate!
R0 = []
for w in A['firm']:
    if not w['h1'] or len(set(w['l0'])) == 1: continue
    q = w['q']; O = sorted(set(w['l0']))
    for i in range(4):
        if w['s'][i] in O and w['h1'][i] in O:
            R0.append((q, [[w['l0'][i]==o, sum(w['l0'][j]==o for j in range(4) if j!=i), o==G[q]] for o in O], O.index(w['s'][i]), O.index(w['h1'][i])))
uq0 = sorted({r[0] for r in R0}); qx = {q: i for i, q in enumerate(uq0)}
n0 = len(R0); X0 = np.zeros((n0, 4, 3), np.float32); M0 = np.zeros((n0, 4), np.float32)
ys0 = np.zeros((n0, 4), np.float32); yd0 = np.zeros((n0, 4), np.float32); qi0 = np.zeros(n0, int)
for z, (q, f, a, b) in enumerate(R0):
    X0[z, :len(f)] = f; M0[z, :len(f)] = 1; ys0[z, a] = 1; yd0[z, b] = 1; qi0[z] = qx[q]

X0_t, M0_t, ys0_t, yd0_t, qi0_t = map(torch.tensor, (X0, M0, ys0, yd0, qi0))
R_mc = 512
EPS = torch.tensor(np.random.default_rng(0).normal(size=(len(uq0), R_mc, 4)), dtype=torch.float32)

# Model 1: separate sigma_alone and sigma_debate on SAME eps[q, o] (allows scale difference in shared pull!)
# Model 2: single shared sigma (same scale in alone and debate)
for nm, tie_sigma in (('shared same sigma', True), ('separate sigma_s, sigma_d (same eps)', False)):
    p = torch.tensor([2.5, 0.4, 0.6, 1.5, 1.4, 0.6, 1.0, 1.0], requires_grad=True)
    opt = torch.optim.LBFGS([p], max_iter=50, line_search_fn='strong_wolfe', tolerance_change=1e-7)
    def ll_re(p_):
        ks, cs, ts, kd, cd, td, ss, sd = p_
        ss_ = torch.abs(ss); sd_ = ss_ if tie_sigma else torch.abs(sd)
        us = (ks*X0_t[...,0] + cs*X0_t[...,1] + ts*X0_t[...,2])[:, None] + ss_*EPS[qi0_t]
        ud = (kd*X0_t[...,0] + cd*X0_t[...,1] + td*X0_t[...,2])[:, None] + sd_*EPS[qi0_t]
        bm = (M0_t == 0)[:, None, :]
        us = us.masked_fill(bm, -1e9); ud = ud.masked_fill(bm, -1e9)
        lps = (torch.log_softmax(us, 2).masked_fill(bm, 0.0) * ys0_t[:, None]).sum(2)
        lpd = (torch.log_softmax(ud, 2).masked_fill(bm, 0.0) * yd0_t[:, None]).sum(2)
        T = torch.zeros(len(uq0), R_mc).index_add(0, qi0_t, lps + lpd)
        return (torch.logsumexp(T, 1) - math.log(R_mc)).sum() / (2 * n0)
    def cl():
        opt.zero_grad(); L = -ll_re(p) + 1e-4*(p**2).sum(); L.backward(); return L
    opt.step(cl)
    pv = p.detach().numpy()
    ss_v = abs(pv[6]); sd_v = ss_v if tie_sigma else abs(pv[7])
    print(f'  {nm:38s}: LL={ll_re(p.detach()).item():.4f}')
    print(f'    alone:  own={pv[0]:.2f} peer={pv[1]:.2f} right={pv[2]:.2f} sigma={ss_v:.2f}')
    print(f'    debate: own={pv[3]:.2f} peer={pv[4]:.2f} right={pv[5]:.2f} sigma={sd_v:.2f}')
    print(f'    diff:   own={pv[3]-pv[0]:+.2f} peer={pv[4]-pv[1]:+.2f} right={pv[5]-pv[2]:+.2f}')
