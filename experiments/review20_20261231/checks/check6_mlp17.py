"""Audit of Claim 6: mlp17/train.py, plant.py, embed.py."""
import os
import json, collections
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
M17 = f'{ROOT}/experiments/mlp17_20261231'
D = json.load(open(f'{M17}/data.json'))
S, ALL = D['S'], D['ALL']
X_emb = np.load(f'{M17}/emb.npz')['X'].astype(np.float32)

print('=== 1. DATA INTEGRITY & DUPLICATE QUESTIONS CHECK ===')
qs_S = [w['q'] for w in S]
qs_ALL = [w['q'] for w in ALL]
print(f'S: len={len(S)}, unique q={len(set(qs_S))}, sets={dict(collections.Counter(w["set"] for w in S))}')
print(f'ALL: len={len(ALL)}, unique q={len(set(qs_ALL))}')
none_h1 = sum(x is None for w in S for x in w['h1'])
print(f'None labels in S h1: {none_h1} / {4*len(S)}')
print(f'Embedding shape: {X_emb.shape}, finite={np.isfinite(X_emb).all()}, norms mean={np.linalg.norm(X_emb, axis=1).mean():.4f}')

# Check debate accuracy difference: embed.py orchestrator tie-break vs fair tie-share
def tie_share(w):
    c = collections.Counter(x for x in w['h1'] if x)
    return 0
print(f'Debate acc in data.json (embed.py): {np.mean([w["debate"] for w in S]):.4f}')

print('\n=== 2. VERIFY MLP WEIGHT COLLAPSE AT wd=0.2 IN TRAIN.PY ===')
import sys
sys.path.insert(0, M17)
import train as tr_mod

# Fit fold 0 MLP at wd in (0.002, 0.01, 0.05, 0.2) and inspect parameter norms & predictions!
te = np.where(tr_mod.fold == 0)[0]
tr = np.where((tr_mod.fold != 0) & tr_mod.has)[0]
def red(trn):
    out = []
    for C in (tr_mod.C0, tr_mod.C1):
        Z = C[trn].reshape(-1, C.shape[2])
        u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        W = vt[:tr_mod.P]; F = C @ W.T
        out.append(F / (F[trn].reshape(-1, tr_mod.P).std(0) + 1e-9))
    return out
F0, F1 = red(tr)
T = lambda x, i: torch.tensor(x[i], dtype=torch.float32)
t_dat = [T(x, tr) for x in (tr_mod.V, F0, F1, tr_mod.A0, tr_mod.A1, tr_mod.M)]
e_dat = [T(x, te) for x in (tr_mod.V, F0, F1, tr_mod.A0, tr_mod.A1, tr_mod.M)]
y_tr = T(tr_mod.Y, tr)

for kind, wds in (('mlp', (0.002, 0.01, 0.05, 0.2)), ('linear', (0.01, 0.05, 0.2, 1.0))):
    for wd in wds:
        torch.manual_seed(0)
        N = tr_mod.Net(F0.shape[2], kind)
        txt = [p for k, p in N.named_parameters() if not k.startswith('v.')]
        g = [{'params': N.v.parameters(), 'weight_decay': .02}, {'params': txt, 'weight_decay': wd}]
        o = torch.optim.AdamW(g, lr=.02)
        for q in o.param_groups: q['l2'] = q['weight_decay']; q['weight_decay'] = 0
        for _ in range(250):
            N.train(); o.zero_grad()
            L = -(torch.log_softmax(N(*t_dat), 1).masked_fill(t_dat[5]==0, 0) * y_tr).sum(1).mean() + sum(q['l2']*(p**2).sum() for q in o.param_groups for p in q['params'])
            L.backward(); o.step()
        N.eval()
        with torch.no_grad():
            f0_out = N.f0(e_dat[1]).abs().max().item()
            f1_out = N.f1(e_dat[2]).abs().max().item()
            txt_norm = sum(p.norm().item()**2 for p in txt)**0.5
            v_w = N.v.weight.numpy().round(3).tolist()
        print(f'  fold0 {kind:6s} wd={wd:<5} | txt_L2_norm={txt_norm:.5f} max|f0|={f0_out:.5f} max|f1|={f1_out:.5f} v_w={v_w}')

print('\n=== 3. DOES FULL 1024-DIM CENTERED EMBEDDING (NO PCA TRUNCATION) HAVE ANY SIGNAL? ===')
# Test direct L2-regularized pairwise/multinomial logistic regression on FULL 1024-dim centered C0 and C1 (no PCA bottleneck!)
# 10-fold CV using exact same fold split as train.py
K = 8
C0_full = tr_mod.C0  # (n, 4, 1024), already question-centered
C1_full = tr_mod.C1  # (n, 4, 1024)
# For each option o, sum of supporter centered embeddings: (n, K, 1024)
S0 = np.einsum('nik,nid->nkd', tr_mod.A0, C0_full)  # (n, K, 1024)
S1 = np.einsum('nik,nid->nkd', tr_mod.A1, C1_full)  # (n, K, 1024)
# Also test MEAN supporter embedding (normalized by vote count) and raw agent-level right-vs-wrong on splits!
cnt0 = np.maximum(tr_mod.A0.sum(1, keepdims=True).transpose(0,2,1), 1.0)
M0 = S0 / cnt0

# Direct agent-level within-question pairwise classification on ALL 1024 dims (centered C0)
# Using ridge logistic regression on pairs (i right, j wrong) with diff = C0[a,i] - C0[a,j]
pair_diffs = []; pair_fold = []; pair_q = []
for a, w in enumerate(S):
    for i in range(4):
        for j in range(4):
            if w['l0'][i] == w['g'] and w['l0'][j] != w['g']:
                pair_diffs.append(C0_full[a, i] - C0_full[a, j])
                pair_fold.append(tr_mod.fold[a])
                pair_q.append(a)
pair_diffs = np.array(pair_diffs); pair_fold = np.array(pair_fold); pair_q = np.array(pair_q)
# Symmetrize (+/-) for standard logistic regression
for C_reg in (0.01, 0.1, 1.0, 10.0):
    preds = np.zeros(len(pair_diffs))
    for k in range(10):
        tr_m = pair_fold != k; te_m = pair_fold == k
        Xtr = np.vstack([pair_diffs[tr_m], -pair_diffs[tr_m]])
        ytr = np.r_[np.ones(tr_m.sum()), np.zeros(tr_m.sum())]
        clf = LogisticRegression(C=C_reg, fit_intercept=False, max_iter=500)
        clf.fit(Xtr, ytr)
        preds[te_m] = pair_diffs[te_m] @ clf.coef_[0]
    acc_p = ((preds > 0) + 0.5 * (preds == 0)).mean()
    # Bootstrap by split question
    u_pq = np.unique(pair_q); q_map = {q: np.where(pair_q == q)[0] for q in u_pq}
    rng = np.random.default_rng(0)
    bs = [((preds[ix] > 0) + 0.5*(preds[ix] == 0)).mean() for ix in (np.concatenate([q_map[q] for q in rng.choice(u_pq, len(u_pq))]) for _ in range(1000))]
    print(f'  Full 1024d centered C0 pairwise LogReg (C={C_reg:<4}): right>wrong = {acc_p:.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}] (n={len(pair_diffs)} pairs)')

# Also test full 1024d C0+C1 added to votes V in multinomial choice (nested or grid L2)
for lam in (0.1, 1.0, 10.0, 100.0):
    Q_acc = np.zeros(tr_mod.n)
    for k in range(10):
        te = np.where(tr_mod.fold == k)[0]; tr = np.where((tr_mod.fold != k) & tr_mod.has)[0]
        # Features: V (3) + S0 (1024) + S1 (1024)
        Xtr = np.concatenate([tr_mod.V[tr], S0[tr], S1[tr]], axis=-1)
        Xte = np.concatenate([tr_mod.V[te], S0[te], S1[te]], axis=-1)
        Mtr = tr_mod.M[tr]; Ytr = tr_mod.Y[tr]
        reg = np.r_[np.full(3, 0.02), np.full(2048, lam)]
        def fn(w):
            u = np.where(Mtr > 0, Xtr @ w, -1e9); u = u - u.max(1, keepdims=True)
            e = np.exp(u); s = e.sum(1); P = e / s[:, None]
            loss = -(np.where(Ytr > 0, u, 0).sum(1) - np.log(s)).mean() + (reg * w * w).sum()
            grad = -((Ytr - P)[..., None] * Xtr).sum(1).mean(0) + 2 * reg * w
            return loss, grad
        w = minimize(fn, np.zeros(2051), jac=True, method='L-BFGS-B', options=dict(maxiter=200)).x
        sc = np.where(tr_mod.M[te] > 0, Xte @ w, -1e9)
        Q_acc[te] = tr_mod.credit(sc, tr_mod.Y[te], tr_mod.M[te])
    votes_acc = json.load(open(f'{M17}/scores.json'))['votes']
    diff = Q_acc - np.array(votes_acc)
    I = np.random.default_rng(0).integers(0, tr_mod.n, (10000, tr_mod.n))
    print(f'  Full 1024d C0+C1 + votes multinomial (lam={lam:<5}): right={Q_acc.mean():.3f} | minus votes {diff.mean():+.3f} [{np.percentile(diff[I].mean(1),2.5):+.3f}, {np.percentile(diff[I].mean(1),97.5):+.3f}]')

print('\n=== 4. CHECK PLANT.PY: DOES PRETRAINED OR FULL-DIM ALSO WORK, AND WHY DID PLANT.PY USE IN-SAMPLE PC5? ===')
# Check plant.py's direction c: what is variance before vs after planting s=0.5 and s=1.0?
Z = tr_mod.C0.reshape(-1, tr_mod.C0.shape[2])
vals, vecs = np.linalg.eigh(np.cov(Z.T))
c = vecs[:, -5].astype(np.float32)
sd = (Z @ c).std()
R_lbl = np.array([[l == w['g'] for l in w['l0']] for w in S], np.float32)
for s_val in (0.5, 1.0):
    C_pl = tr_mod.C0 + (s_val * sd * R_lbl)[..., None] * c
    C_pl -= C_pl.mean(1, keepdims=True)
    Z_pl = C_pl.reshape(-1, C_pl.shape[2])
    vals_pl = np.linalg.eigh(np.cov(Z_pl.T))[0]
    new_var = (Z_pl @ c).var()
    rank = int((vals_pl > new_var).sum()) + 1
    print(f'  plant s={s_val}: original PC5 var={sd**2:.5f} (PC1={vals[-1]:.5f}), after planting var={new_var:.5f} (effective rank ~#{rank})')
