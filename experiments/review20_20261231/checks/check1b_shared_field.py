"""Deep audit of shared.py and field.py:
1. shared.py: Powell maxiter=12 convergence, R=256 vs R=2048, 4-fold CV, run-level vs question-level pull on Qwen3.8, fixed sim() with mask_cur.
2. field.py: prove lone contamination on Qwen4 (solo re-check gets unseen peers from lone!) and Qwen3.8, test clean popularity + hidden pull.
"""
import json, glob, collections, hashlib, math, os
import numpy as np
import torch

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
A = json.load(open(f'{L18}/all.json'))
G = A['gold']

print('=== A. SHARED.PY: 4-FOLD CV, L-BFGS vs POWELL, R=256 vs R=2048, RUN vs QUESTION LEVEL ===')
def eval_shared(M, level='question', R=256, folds=(0,1,2,3)):
    P = collections.defaultdict(list)
    for idx, w in enumerate(A['deb']):
        if w['model'] == M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0])) > 1:
            key = w['q'] if level == 'question' else f"{w['q']}__run{idx}"
            P[key].append(w)
    keys = sorted(P)
    q_of_key = [k.split('__run')[0] for k in keys]
    TR = []
    for a, k in enumerate(keys):
        q = q_of_key[a]
        O = sorted({x for w in P[k] for x in w['H'][0]})[:8]
        for w in P[k]:
            for t in range(len(w['H']) - 1):
                x, y = w['H'][t], w['H'][t+1]
                if None in x or len(set(x)) == 1 or not set(x) <= set(O): continue
                for i in range(4):
                    if y[i] in x:
                        TR.append((a, int(t > 0), [[x[i]==o, sum(x[j]==o for j in range(4) if j!=i), o in x, o==G[q], y[i]==o] for o in O] + [[0]*5]*(8-len(O))))
    qi = torch.tensor([z[0] for z in TR])
    late = torch.tensor([z[1] for z in TR]).bool()
    Z = torch.tensor(np.array([z[2] for z in TR], np.float32))
    own, pe, mk, rt, ch = Z[...,0], Z[...,1], Z[...,2], Z[...,3], Z[...,4]
    rg = np.random.default_rng(0)
    EPS = torch.tensor(rg.normal(size=(len(keys), R, 8)), dtype=torch.float32)
    cnt = torch.bincount(qi, minlength=len(keys)).float()
    fold_id = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 4 for q in q_of_key])

    def ll(p, sig=True):
        k1, c1, k2, c2, tau, s = p
        s_eff = torch.abs(s) if sig else torch.tensor(0.0)
        base = torch.where(late[:, None], k2*own + c2*pe, k1*own + c1*pe) + tau*rt
        u = torch.where(mk > 0, base, torch.tensor(-1e9))[:, None, :] + s_eff * EPS[qi] * (mk > 0)[:, None, :]
        lp = (torch.log_softmax(u, 2).masked_fill((mk == 0)[:, None, :], 0.0) * ch[:, None, :]).sum(2)
        T = torch.zeros(len(keys), R).index_add(0, qi, lp)
        return torch.logsumexp(T, 1) - math.log(R)

    gains_all = np.zeros(len(keys))
    nll_ind_tot = 0.0; nll_sh_tot = 0.0; n_tot = 0.0
    params_sh = []
    for fd in folds:
        tst = torch.tensor(fold_id == fd)
        trn = ~tst
        res = {}
        for nm, sg in (('ind', False), ('sh', True)):
            p = torch.tensor([1.2, 1.1, .8, .9, .4, .8], requires_grad=True)
            opt = torch.optim.LBFGS([p], max_iter=30, line_search_fn='strong_wolfe', tolerance_change=1e-7)
            def closure():
                opt.zero_grad()
                L = -ll(p, sg)[trn].sum() / cnt[trn].sum() + 1e-4 * (p**2).sum()
                L.backward()
                return L
            opt.step(closure)
            res[nm] = p.detach()
        with torch.no_grad():
            l_ind = ll(res['ind'], False)
            l_sh = ll(res['sh'], True)
            g = (l_sh - l_ind)[tst].numpy()
            gains_all[fold_id == fd] = g
            nll_ind_tot += -l_ind[tst].sum().item()
            nll_sh_tot += -l_sh[tst].sum().item()
            n_tot += cnt[tst].sum().item()
            params_sh.append(res['sh'].numpy())
            if len(folds) == 1 or fd == 0:
                print(f'  {M} level={level:8s} R={R:4d} fold={fd}: ind={-l_ind[tst].sum().item()/cnt[tst].sum().item():.4f} sh={-l_sh[tst].sum().item()/cnt[tst].sum().item():.4f} gain={g.sum()/cnt[tst].sum().item():+.4f} params={np.round(res["sh"].numpy(),2).tolist()}')
    if len(folds) == 4:
        # Bootstrap by UNIQUE QUESTION
        uq = sorted(set(q_of_key))
        q2idx = {q: i for i, q in enumerate(uq)}
        qix = np.array([q2idx[q] for q in q_of_key])
        gs = np.bincount(qix, gains_all)
        cs = np.bincount(qix, cnt.numpy())
        I = np.random.default_rng(0).integers(0, len(uq), (5000, len(uq)))
        z = gs[I].sum(1) / cs[I].sum(1)
        mean_p = np.mean([np.r_[p[:5], abs(p[5])] for p in params_sh], 0)
        print(f'  >>> 4-FOLD {M} level={level:8s} R={R:4d}: ind={nll_ind_tot/n_tot:.4f} sh={nll_sh_tot/n_tot:.4f} gain={gains_all.sum()/n_tot:+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}] mean_p={np.round(mean_p,2).tolist()}')

eval_shared('Qwen4', 'question', R=256, folds=(0,1,2,3))
eval_shared('Qwen4', 'question', R=2048, folds=(0,))
eval_shared('Qwen3.8', 'question', R=256, folds=(0,1,2,3))
eval_shared('Qwen3.8', 'question', R=2048, folds=(0,))
eval_shared('Qwen3.8', 'run', R=256, folds=(0,1,2,3))

print('\n=== B. SHARED.PY: SIM() WITH MASK_CUR (FIXING 0-VOTE REVIVALS) ===')
def sim_shared(M, pars, sg, mask_cur):
    P = collections.defaultdict(list)
    for w in A['deb']:
        if w['model'] == M and w['plain'] and None not in w['H'][0] and len(set(w['H'][0])) > 1:
            P[w['q']].append(w)
    qs = sorted(P)
    W = [(w['H'][0], G[q]) for q in qs for w in P[q]]
    O = [sorted(set(w)) for w, _ in W]
    N = 300
    k1, c1, k2, c2, tau, sig = pars
    sig = abs(sig) if sg else 0.0
    m0 = np.array([[k < len(o) for k in range(4)] for o in O])[:, None]
    g = np.array([O[a].index(b) if b in O[a] else -1 for a, (_, b) in enumerate(W)])
    for s in (0, 0.5, 1.0, 1.5):
        S = np.repeat(np.array([[O[a].index(x) for x in w] for a, (w, _) in enumerate(W)])[:, None], N, 1)
        S0 = S.copy()
        r = np.random.default_rng(1)
        e = sig * r.normal(size=(len(W), N, 4)) + tau * (np.arange(4) == g[:, None, None])
        out = []
        for t in range(5):
            k, c = (k1, c1) if t == 0 else (k2, c2)
            H = S[..., None] == np.arange(4)
            cn = H.sum(2)  # (len(W), N, 4)
            m = (cn > 0) if mask_cur else m0
            Zz = np.zeros_like(S)
            for i in range(4):
                u = np.where(m, k * H[:, :, i] + s * c * (cn - H[:, :, i]) + e, -1e9)
                Zz[:, :, i] = (u + r.gumbel(size=u.shape)).argmax(2)
            S = Zz
            cn = (S[..., None] == np.arange(4)).sum(2)
            v = cn + 1e-3 * (S0[..., None] == np.arange(4)).sum(2)
            top = v >= v.max(2, keepdims=True) - 1e-9
            out.append(np.where(g[:, None] >= 0, np.take_along_axis(top, np.maximum(g, 0)[:, None, None], 2)[..., 0] / top.sum(2), 0).mean())
        print(f'  {M} sg={int(sg)} mask_cur={int(mask_cur)} react x{s:<3}: r1={out[0]:.3f} r5={out[4]:.3f}')

sim_shared('Qwen4', (1.92, 1.79, 1.34, 1.17, .83, 1.19), True, False)
sim_shared('Qwen4', (1.92, 1.79, 1.34, 1.17, .83, 1.19), True, True)
sim_shared('Qwen4', (1.42, 1.34, 1.16, 1.02, .56, 0.0), False, False)
sim_shared('Qwen4', (1.42, 1.34, 1.16, 1.02, .56, 0.0), False, True)

print('\n=== C. FIELD.PY: CLEAN vs CONTAMINATED LONE ON QWEN3.8 (DEBATES) AND QWEN4 (SPLIT155) ===')
# On Qwen3.8: use ONLY confirm200x2 + repeat2 debates where we have CLEAN sc20 (excluding a1..a4)
R_bf = f'{ROOT}/bf/healthcare_'
fr3 = collections.defaultdict(collections.Counter)
for l in open(glob.glob(R_bf + 'sc20_vote_confirm200x2_2*/panel/decisions.jsonl')[0]):
    r = json.loads(l)
    for a, x in r['labels'].items():
        if x and a not in ('a1', 'a2', 'a3', 'a4'):
            fr3[r['id']][x] += 1

def run_field_q3(clean_lone=True, R=192):
    deb = [w for w in A['deb'] if w['model'] == 'Qwen3.8' and w['plain'] and None not in w['H'][0] and w['q'] in fr3]
    lone = collections.defaultdict(collections.Counter)
    if clean_lone:
        for q, c in fr3.items(): lone[q].update(c)
    else:
        for q, v in json.load(open(f'{L18}/samples.json')).items(): lone[q].update(v)
        for w in deb: lone[w['q']].update(w['H'][0])
    tr = []
    for w in deb:
        for t in range(len(w['H']) - 1):
            x, y = w['H'][t], w['H'][t+1]
            if None in x or len(set(x)) == 1: continue
            for i in range(4):
                if y[i] in x:
                    tr.append((w['q'], int(t > 0), x[i], [x[j] for j in range(4) if j != i], sorted(set(x)), y[i]))
    qs = sorted({z[0] for z in tr}); qx = {q: i for i, q in enumerate(qs)}; KO = 8
    tmp = collections.defaultdict(set)
    for z in tr: tmp[z[0]] |= set(z[4])
    opt = {q: sorted(v)[:KO] for q, v in tmp.items()}
    tr = [z for z in tr if set(z[4]) <= set(opt[z[0]])]
    n = len(tr); qi = torch.tensor([qx[z[0]] for z in tr]); ty = torch.tensor([z[1] for z in tr])
    F = np.zeros((n, KO, 4), np.float32)
    for a, z in enumerate(tr):
        for j, o in enumerate(opt[z[0]]):
            F[a, j] = [z[2] == o, z[3].count(o), o in z[4], o == z[5]]
    F = torch.tensor(F)
    rng = np.random.default_rng(0)
    # Also compute deterministic log-popularity log((count+0.5)/(total+5)) vs field.py's gamma(0.05+count)
    al = np.full((len(qs), KO), .05)
    LP_det = np.zeros((len(qs), KO), np.float32)
    for q in qs:
        tot = sum(lone[q].values())
        for j, o in enumerate(opt[q]):
            al[qx[q], j] += lone[q][o]
            LP_det[qx[q], j] = math.log((lone[q][o] + 0.5) / (tot + 5.0))
    LP = torch.tensor(np.log(np.maximum(rng.gamma(np.repeat(al[:, None], R, 1)), 1e-12)), dtype=torch.float32)
    LP = LP - LP.mean(2, keepdim=True)
    LP_det_t = torch.tensor(LP_det)[:, None, :]
    EPS = torch.tensor(rng.normal(size=(len(qs), R, KO)), dtype=torch.float32)
    RT = torch.tensor([[float(j < len(opt[q]) and opt[q][j] == G[q]) for j in range(KO)] for q in qs])
    cnt = torch.bincount(qi, minlength=len(qs)).float()
    fold_id = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 4 for q in qs])

    def eval_config(use_det=False):
        lp_use = LP_det_t if use_det else LP
        gains = {nm: np.zeros(len(qs)) for nm in ('no_field', 'pop+right', 'pull+right', 'all_three')}
        for fd in range(4):
            tst = torch.tensor(fold_id == fd)
            w_tr = (~tst).float()
            for nm, use in (('no_field', (0,0,0)), ('pop+right', (1,0,1)), ('pull+right', (0,1,1)), ('all_three', (1,1,1))):
                p = torch.tensor([1.5, 1.3, 1., 1., .3, .8, .5], requires_grad=True)
                o = torch.optim.LBFGS([p], max_iter=30, line_search_fn='strong_wolfe', tolerance_change=1e-6)
                def ll_fn(p):
                    k1, c1, k2, c2, th, sg, ta = p
                    own = torch.stack([k1, k2])[ty]; pe = torch.stack([c1, c2])[ty]
                    e = (th * lp_use if use[0] else 0) + (sg * EPS if use[1] else 0) + (ta * RT[:, None] if use[2] else 0)
                    u = (own[:, None]*F[...,0] + pe[:, None]*F[...,1])[:, None] + e[qi]
                    u = u.masked_fill(F[:, None, :, 2] == 0, -1e9)
                    lp = (torch.log_softmax(u, 2).masked_fill(F[:, None, :, 2] == 0, 0) * F[:, None, :, 3]).sum(2)
                    T = torch.zeros(len(qs), R).index_add(0, qi, lp)
                    return torch.logsumexp(T, 1) - math.log(R)
                def cl():
                    o.zero_grad(); L = -(ll_fn(p) * w_tr).sum() / (cnt * w_tr).sum() + 1e-4 * (p**2).sum(); L.backward(); return L
                o.step(cl)
                with torch.no_grad():
                    gains[nm][fold_id == fd] = ll_fn(p.detach())[tst].numpy()
        c = cnt.numpy(); I = np.random.default_rng(0).integers(0, len(c), (5000, len(c)))
        tag = f'clean={int(clean_lone)} det_LP={int(use_det)}'
        print(f'  Q3 4-fold ({tag}, {len(qs)} q, {n} ch): ' + ' | '.join(f'{k}={-gains[k].sum()/c.sum():.4f}' for k in gains))
        for a, b in (('all_three', 'pop+right'), ('all_three', 'pull+right'), ('pop+right', 'no_field')):
            g = gains[a] - gains[b]; z = g[I].sum(1) / c[I].sum(1)
            print(f'     {a} vs {b}: {g.sum()/c.sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]')

    eval_config(False)
    eval_config(True)

run_field_q3(clean_lone=False)
run_field_q3(clean_lone=True)
