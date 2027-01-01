"""Definitive test of Claim 2:
1. Fit hierarchical marginal likelihood on Qwen3.8 confirm200x2 + repeat2 (4 runs/question):
   e[run, o] = theta * log_pf[q, o] + tau * right[q, o] + sigma_q * eps_q[q, o] + sigma_r * eps_r[run, o]
   Decompose how much of the pull is: (a) known popularity (clean 32 fresh samples), (b) question-level hidden pull sigma_q, (c) run-level hidden pull sigma_r!
2. Re-evaluate runpull.py agreement under:
   - measured vs fixed-mask shared (0.580) with CI
   - popularity + run-level pull (redrawn each run) vs popularity + question-level pull (shared)!
"""
import os
import json, glob, collections, itertools, hashlib, math
import numpy as np
import torch

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R_bf = f'{ROOT}/bf/healthcare_'
AZ = 'ABCDEFGHIJ'

def rd(n):
    L = collections.defaultdict(dict); G = {}
    for l in open(glob.glob(R_bf + n)[0] + '/panel/decisions.jsonl'):
        r = json.loads(l)
        L[r['run']][r['round']] = r['labels']
        G[r['id']] = r['gold']
    return L, G

v1, G = rd('vanilla_debate_confirm200x2_2*/')
v2, _ = rd('vanilla_debate_confirm_repeat2_200x2_2*/')
sc, _ = rd('sc20_vote_confirm200x2_2*/')
qs_all = sorted(G)

# Clean fresh popularity (32 samples per q, excluding a1..a4)
fr = collections.defaultdict(list)
for k in sc:
    fr[k.split('#')[0]] += [x for a, x in sc[k][0].items() if x and a not in ('a1','a2','a3','a4')]
pf = {q: np.array([(fr[q].count(o) + .5) / (len(fr[q]) + 5) for o in AZ]) for q in qs_all}

# Build runs list for v1 and v2
runs = []
for src_name, V in (('v1', v1), ('v2', v2)):
    for k in sorted(V):
        H = [[V[k][t].get(f'a{i}') for i in range(1,5)] for t in range(6)]
        if None not in H[0] and len(set(H[0])) > 1:
            runs.append((k.split('#')[0], f'{src_name}:{k}', H))

qs = sorted({q for q, _, _ in runs})
qx = {q: i for i, q in enumerate(qs)}
rx = {rk: i for i, (_, rk, _) in enumerate(runs)}
rq_map = np.array([qx[q] for q, _, _ in runs])

# Build option set per question (union of H[0] across its runs, max 8)
tmp = collections.defaultdict(set)
for q, _, H in runs: tmp[q] |= set(H[0])
opt = {q: sorted(v)[:8] for q, v in tmp.items()}
KO = 8

TR = []
for q, rk, H in runs:
    O = opt[q]
    for t in range(5):
        x, y = H[t], H[t+1]
        if None in x or len(set(x)) == 1 or not set(x) <= set(O): continue
        for i in range(4):
            if y[i] in x:
                TR.append((qx[q], rx[rk], int(t > 0),
                           [[x[i]==o, sum(x[j]==o for j in range(4) if j!=i), o in x, o==G[q], math.log(pf[q][AZ.index(o)]), y[i]==o] for o in O]
                           + [[0]*6]*(KO - len(O))))

qi = torch.tensor([z[0] for z in TR])
ri = torch.tensor([z[1] for z in TR])
late = torch.tensor([z[2] for z in TR]).bool()
Z = torch.tensor(np.array([z[3] for z in TR], np.float32))
own, pe, mk, rt, lpop, ch = [Z[..., j] for j in range(6)]
cnt_q = torch.bincount(qi, minlength=len(qs)).float()
fold_q = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 4 for q in qs])

# Hierarchical marginal likelihood:
# For each question q, draw R_q samples of eps_q; for each run r of q, draw R_r samples of eps_r?
# Even cleaner: within each question q, draw R_q=64 outer samples of eps_q, and for EACH run r independently
# integrate over R_r=64 inner samples of eps_r!
# Because conditioned on eps_q, the runs of question q are CONDITIONALLY INDEPENDENT!
# log P(data_q) = log (1/R_q) sum_{a=1}^{R_q} prod_{r in runs(q)} [ (1/R_r) sum_{b=1}^{R_r} P(data_r | eps_q[a], eps_r[b]) ]
# Exact, low variance, no joint curse of dimensionality!

R_q = 128; R_r = 64
rng = np.random.default_rng(0)
EPS_Q = torch.tensor(rng.normal(size=(len(qs), R_q, KO)), dtype=torch.float32)
EPS_R = torch.tensor(rng.normal(size=(len(runs), R_r, KO)), dtype=torch.float32)
# Group choices by run for fast vectorized evaluation
run_q = torch.tensor(rq_map, dtype=torch.long)

def log_lik_q(p, use_pop, use_sq, use_sr):
    k1, c1, k2, c2, tau, th, sq, sr = p
    th_e = th if use_pop else 0*th
    sq_e = torch.abs(sq) if use_sq else 0*sq
    sr_e = torch.abs(sr) if use_sr else 0*sr
    base = torch.where(late[:, None], k2*own + c2*pe, k1*own + c1*pe) + tau*rt + th_e*lpop
    # Evaluate per choice over (R_q, R_r) — do loop over R_q chunks to save RAM (only ~1800 choices!)
    # Shape: choices=N, KO=8.
    # For each outer draw a in 0..R_q:
    # Actually we can chunk R_q by 16!
    n_runs = len(runs)
    run_ll_given_q = torch.zeros(n_runs, R_q)
    b_mk = (mk == 0)
    for a0 in range(0, R_q, 16):
        a1 = min(R_q, a0 + 16)
        # base: (N, 1, 1, KO), eq: (N, blk, 1, KO), er: (N, 1, R_r, KO)
        eq = EPS_Q[qi, a0:a1, :].unsqueeze(2)
        er = EPS_R[ri, :, :].unsqueeze(1) if use_sr else torch.zeros(len(TR), 1, 1, KO)
        rr = R_r if use_sr else 1
        u = base[:, None, None, :] + sq_e * eq + sr_e * er
        u = u.masked_fill(b_mk[:, None, None, :], -1e9)
        lp = (torch.log_softmax(u, -1).masked_fill(b_mk[:, None, None, :], 0.0) * ch[:, None, None, :]).sum(-1)  # (N, blk, rr)
        T_run = torch.zeros(n_runs, a1 - a0, rr).index_add(0, ri, lp)
        run_ll_given_q[:, a0:a1] = torch.logsumexp(T_run, 2) - math.log(rr)
    # Sum across runs belonging to each question q
    T_q = torch.zeros(len(qs), R_q).index_add(0, run_q, run_ll_given_q)
    return torch.logsumexp(T_q, 1) - math.log(R_q)

print(f'Data: {len(qs)} questions, {len(runs)} split runs, {len(TR)} agent-round choices')

models = [
    ('indep (no pop, no pull)',        False, False, False),
    ('pop only (no hidden pull)',      True,  False, False),
    ('run-only pull (no pop)',         False, False, True),
    ('question-only pull (no pop)',    False, True,  False),
    ('both q + run pull (no pop)',     False, True,  True),
    ('pop + run-only pull',            True,  False, True),
    ('pop + question-only pull',       True,  True,  False),
    ('pop + both q + run pull',        True,  True,  True),
]

res_ll = {}; res_p = {}
for nm, up, usq, usr in models:
    # Full fit for parameter estimates
    p0 = torch.tensor([1.4, 1.3, 0.9, 1.0, 0.6, 0.3 if up else 0.0, 1.0 if usq else 0.0, 1.0 if usr else 0.0], requires_grad=True)
    opt_l = torch.optim.LBFGS([p0], max_iter=25, line_search_fn='strong_wolfe', tolerance_change=1e-6)
    def cl():
        opt_l.zero_grad()
        L = -log_lik_q(p0, up, usq, usr).sum() / cnt_q.sum() + 1e-4 * (p0**2).sum()
        L.backward()
        return L
    opt_l.step(cl)
    pf_est = p0.detach().numpy()
    pf_est[6] = abs(pf_est[6]) if usq else 0.0
    pf_est[7] = abs(pf_est[7]) if usr else 0.0
    res_p[nm] = pf_est

    # 4-fold CV by question
    ll_cv = np.zeros(len(qs))
    for fd in range(4):
        tst = torch.tensor(fold_q == fd); trn = ~tst
        pf_ = torch.tensor(pf_est, dtype=torch.float32, requires_grad=True)
        opt2 = torch.optim.LBFGS([pf_], max_iter=20, line_search_fn='strong_wolfe', tolerance_change=1e-6)
        def cl2():
            opt2.zero_grad()
            L = -log_lik_q(pf_, up, usq, usr)[trn].sum() / cnt_q[trn].sum() + 1e-4 * (pf_**2).sum()
            L.backward()
            return L
        opt2.step(cl2)
        with torch.no_grad():
            ll_cv[fold_q == fd] = log_lik_q(pf_.detach(), up, usq, usr)[tst].numpy()
    res_ll[nm] = ll_cv
    nll_cv = -ll_cv.sum() / cnt_q.sum().item()
    share_q = (pf_est[6]**2 / (pf_est[6]**2 + pf_est[7]**2)) if (pf_est[6]**2 + pf_est[7]**2) > 0 else float('nan')
    print(f'  {nm:30s} 4-fold NLL={nll_cv:.4f} | k1={pf_est[0]:.2f} c1={pf_est[1]:.2f} k2={pf_est[2]:.2f} c2={pf_est[3]:.2f} tau={pf_est[4]:.2f} th={pf_est[5]:.2f} sq={pf_est[6]:.2f} sr={pf_est[7]:.2f} (q-var share={share_q:.2f})', flush=True)

c = cnt_q.numpy(); I = np.random.default_rng(0).integers(0, len(c), (5000, len(c)))
print('\nPairwise 4-fold NLL comparisons (positive = first model better):')
for a, b in [
    ('question-only pull (no pop)', 'run-only pull (no pop)'),
    ('both q + run pull (no pop)', 'question-only pull (no pop)'),
    ('both q + run pull (no pop)', 'run-only pull (no pop)'),
    ('pop + question-only pull', 'pop + run-only pull'),
    ('pop + both q + run pull', 'pop + question-only pull'),
    ('pop + both q + run pull', 'pop + run-only pull'),
    ('pop + both q + run pull', 'pop only (no hidden pull)'),
]:
    g = res_ll[a] - res_ll[b]
    z = g[I].sum(1) / c[I].sum(1)
    print(f'  {a:30s} vs {b:28s}: {g.sum()/c.sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]')

# Now check runpull.py simulation WITH the fitted pop + run-only vs pop + question-only vs pop + both!
print('\n=== RUNPULL.PY AGREEMENT UNDER FITTED HIERARCHICAL MODELS (mask_cur=True, rand_tie=True) ===')
Rn = collections.defaultdict(list)
for q, _, H in runs: Rn[q].append(H)
pr = [(q, a, b) for q in Rn for a, b in itertools.combinations(Rn[q], 2)]
def cnt_az(h): return np.array([sum(x == o for x in h) for o in AZ], float)
top_alpha = lambda H: max(AZ, key=lambda o: (cnt_az(H[5])[AZ.index(o)], cnt_az(H[0])[AZ.index(o)]))
m_meas = np.array([top_alpha(a) == top_alpha(b) for _, a, b in pr], float)
Q_pr = np.array([qx[q] for q, _, _ in pr])
u_pr, ix_pr = np.unique(Q_pr, return_inverse=True)
I_pr = np.random.default_rng(0).integers(0, len(u_pr), (4000, len(u_pr)))
c_pr = np.bincount(ix_pr)
def boot_pr(v):
    s = np.bincount(ix_pr, v); z = s[I_pr].sum(1) / c_pr[I_pr].sum(1)
    return f'{v.mean():+.3f} [{np.percentile(z,2.5):+.3f}, {np.percentile(z,97.5):+.3f}]'

def sim_hier(p_vec, mask_cur=True):
    rng_s = np.random.default_rng(0)
    k1, c1, k2, c2, tau, th, sq, sr = p_vec
    out = []
    for q, a, b in pr:
        O = sorted(set(a[0]) | set(b[0]))
        g = np.array([x == G[q] for x in O], float)
        lp = np.array([math.log(pf[q][AZ.index(x)]) for x in O], float)
        eq = sq * rng_s.normal(size=(300, len(O)))
        e1 = eq + sr * rng_s.normal(size=(300, len(O))) + tau * g + th * lp
        e2 = eq + sr * rng_s.normal(size=(300, len(O))) + tau * g + th * lp
        def go(h, e):
            aa = np.tile(np.array([O.index(x) for x in h]), (len(e), 1))
            C0 = np.eye(len(O))[aa].sum(1)
            for t in range(5):
                H = np.eye(len(O))[aa]; cnts = H.sum(1, keepdims=True)
                kk, cc = (k1, c1) if t == 0 else (k2, c2)
                u = kk * H + cc * (cnts - H) + e[:, None]
                u = np.where(cnts > 0 if mask_cur else (C0 > 0)[:, None], u, -1e9)
                aa = (u + rng_s.gumbel(size=u.shape)).argmax(2)
            sc_ = np.eye(len(O))[aa].sum(1) + 1e-3 * C0 + 1e-6 * rng_s.random((len(e), len(O)))
            return sc_.argmax(1)
        out.append((go(a[0], e1) == go(b[0], e2)).mean())
    return np.array(out)

for nm in ('indep (no pop, no pull)', 'pop only (no hidden pull)', 'run-only pull (no pop)',
           'question-only pull (no pop)', 'both q + run pull (no pop)',
           'pop + run-only pull', 'pop + question-only pull', 'pop + both q + run pull'):
    sim_v = sim_hier(res_p[nm], mask_cur=True)
    print(f'  {nm:30s}: sim={sim_v.mean():.3f} | meas - sim = {boot_pr(m_meas - sim_v)}')
# Also orig runpull params with mask_cur=True vs False
for mc in (False, True):
    sim_v = sim_hier([1.49, 1.42, 0.91, 1.03, 0.83, 0.0, 1.46, 0.0], mask_cur=mc)
    print(f'  ORIG runpull params (mask_cur={int(mc)}): sim={sim_v.mean():.3f} | meas - sim = {boot_pr(m_meas - sim_v)}')
