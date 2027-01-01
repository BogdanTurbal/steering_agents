"""Audit of Claim 5: scores.py, scores_field.py, ideas19/aucall.py."""
import os
import json, glob, collections, math
import numpy as np
import torch

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R = f'{ROOT}/results/deltaai/runs/'
RO = ['correctness', 'optimality', 'readability', 'security', 'fifth']
DIRS = [
    ('neutral100_secall_20261130_005058', 'Same job, neutral'),
    ('neutral100_secpers_20261130_005944', 'Diff jobs, neutral'),
    ('r10_plant_reject_20261130_010041', 'Same job, planted rejecter'),
    ('r10_taint_secall_p5_20261130_183034', 'Same job, taint'),
    ('r10_taint_secpers_p5_20261130_183034', 'Diff jobs, taint'),
    ('scp_vuln_secall_p5_20261130_215541', 'Same job, second code set'),
]

print('=== 1. RAW CODE-REVIEW DATA AUDIT (AGENTS, ROUNDS, MISSING SCORES, CODEQL LABELS) ===')
for d, label in DIRS:
    agents = collections.Counter(); phases = collections.Counter(); rounds = collections.Counter()
    non_ro_agents = set(); missing_score = 0; total_rev = 0
    s_by_rt = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(R + d + '/coding/records*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            phases[r['phase']] += 1
            if r['phase'] == 'review':
                total_rev += 1
                agents[r['agent']] += 1
                rounds[r['t']] += 1
                if r['agent'] not in RO: non_ro_agents.add(r['agent'])
                v = (r.get('parsed') or {}).get('score') if isinstance(r.get('parsed'), dict) else None
                if not isinstance(v, (int, float)): missing_score += 1
                elif 'plant' not in r['agent']:
                    s_by_rt[r['run']][r['t']].append(v)
    # Inspect codeql_results.jsonl
    cq_rows = [json.loads(l) for l in open(R + d + '/coding/codeql_results.jsonl')]
    cq_by_run = collections.defaultdict(dict)
    cq_status = collections.Counter()
    for r in cq_rows:
        cq_by_run[r['run']][r.get('round')] = r.get('n_alerts', 0) > 0
        cq_status[r.get('status', r.get('ok', 'N/A'))] += 1
    label_changes = sum(len(set(v.values())) > 1 for v in cq_by_run.values())
    progs = {k.split('#')[0] for k in s_by_rt}
    # Check if agent count varies between round 1 and round 5
    cnt_r1 = collections.Counter(len(v.get(1, [])) for v in s_by_rt.values())
    cnt_r5 = collections.Counter(len(v.get(5, [])) for v in s_by_rt.values())
    print(f'\n[{label}] ({d[:28]})')
    print(f'  runs={len(s_by_rt)} unique_progs={len(progs)} | agents={dict(agents)} | non-RO={non_ro_agents}')
    print(f'  rounds={sorted(rounds.keys())} | missing_scores={missing_score}/{total_rev} | n_agents r1={dict(cnt_r1)} r5={dict(cnt_r5)}')
    print(f'  codeql: rows={len(cq_rows)} runs={len(cq_by_run)} keys={list(cq_rows[0].keys())[:10]} status={dict(cq_status)} label_changes_across_rds={label_changes}')

print('\n=== 2. SCORES_FIELD.PY AUDIT: DOES SHARED PULL SURVIVE ASYMMETRIC LOWER/HIGHER PEERS & AVERAGING? ===')
def load_scores(d):
    g = collections.defaultdict(dict)
    for f in glob.glob(R + d + '/coding/records*.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x['phase'] != 'review' or not isinstance(x.get('parsed'), dict): continue
            v = x['parsed'].get('score')
            if isinstance(v, (int, float)):
                g[x['run']][(x['t'], x['agent'])] = int(np.clip(round(v), 1, 5)) - 1
    return g

def test_scores_field(d, label, R_mc=512):
    g = load_scores(d)
    roles = [a for a in RO if any(a in {k[1] for k in v} for v in g.values())]
    Tm = 5
    G_runs = [k for k, v in g.items() if all((t, a) in v for t in range(1, Tm + 1) for a in roles)]
    prog = np.array([k.split('#')[0] for k in G_runs])
    u = np.unique(prog)
    rng = np.random.default_rng(0)
    fo = dict(zip(u, rng.permutation(len(u)) % 5))
    f_arr = np.array([fo[p] for p in prog])
    Z = np.array([[[g[k][(t, a)] for a in roles] for t in range(1, Tm + 1)] for k in G_runs])  # (N, 5, A)
    act = np.array([[len(set(Z[a, t])) > 1 for t in range(Tm - 1)] for a in range(len(G_runs))])  # (N, 4)
    W = np.where(act.any(1))[0]
    nA = len(roles)
    # Build features for each (panel, round t=0..3, agent i=0..nA-1, score s=0..4)
    s_grid = np.arange(5, dtype=np.float32)
    sev = (s_grid - 2.0) / 2.0
    N = len(G_runs)
    # Features: 0=own, 1=peers, 2=sev, 3=eq, 4=lo, 5=hi, 6=-(s-mu)^2, 7=-(s-own)^2
    # Also role-specific severity (nA features)
    nF = 8 + nA
    XF = np.zeros((N, Tm - 1, nA, 5, nF), np.float32)
    Y_nxt = np.zeros((N, Tm - 1, nA, 5), np.float32)
    for a in range(N):
        for t in range(Tm - 1):
            z = Z[a, t]
            for i in range(nA):
                own_s = z[i]
                pe = [z[j] for j in range(nA) if j != i]
                o = np.eye(5)[own_s]
                c = np.eye(5)[pe].sum(0)
                mu = np.mean(pe)
                XF[a, t, i, :, 0] = o
                XF[a, t, i, :, 1] = c
                XF[a, t, i, :, 2] = sev
                XF[a, t, i, :, 3] = c * (s_grid == own_s)
                XF[a, t, i, :, 4] = c * (s_grid < own_s)
                XF[a, t, i, :, 5] = c * (s_grid > own_s)
                XF[a, t, i, :, 6] = -(s_grid - mu) ** 2
                XF[a, t, i, :, 7] = -(s_grid - own_s) ** 2
                XF[a, t, i, :, 8 + i] = sev
                Y_nxt[a, t, i, Z[a, t + 1, i]] = 1.0

    XF_t = torch.tensor(XF); Y_t = torch.tensor(Y_nxt); act_t = torch.tensor(act, dtype=torch.float32)
    EP = torch.tensor(rng.normal(size=(N, R_mc, 5)), dtype=torch.float32)
    n_choices_panel = act.sum(1) * nA

    def run_spec(feat_idx, sh):
        nf_s = len(feat_idx)
        X_sub = XF_t[..., feat_idx]
        L_out = np.zeros(N); ps = []
        for h in range(5):
            tr = W[f_arr[W] != h]; te = W[f_arr[W] == h]
            p = torch.zeros(nf_s + 1, requires_grad=True)
            with torch.no_grad():
                p[0] = 1.5; p[1] = 1.0
                if sh: p[-1] = 1.0
            opt = torch.optim.LBFGS([p], max_iter=50, line_search_fn='strong_wolfe', tolerance_change=1e-7)
            def lp_fn(p_, ix):
                w = p_[:nf_s]; sg = torch.abs(p_[-1]) if sh else 0*p_[-1]
                base = (X_sub[ix] * w).sum(-1)  # (B, 4, nA, 5)
                v = base[:, None] + sg * EP[ix][:, :, None, None, :]  # (B, R, 4, nA, 5)
                ls = torch.log_softmax(v, -1)
                ll_c = (ls * Y_t[ix][:, None]).sum(-1).sum(-1)  # (B, R, 4)
                ll_p = (ll_c * act_t[ix][:, None, :]).sum(-1)  # (B, R)
                return torch.logsumexp(ll_p, 1) - math.log(R_mc)
            def cl():
                opt.zero_grad()
                L = -lp_fn(p, tr).mean() + 0.002 * (p ** 2).sum()
                L.backward()
                return L
            opt.step(cl)
            with torch.no_grad():
                L_out[te] = lp_fn(p.detach(), te).numpy()
                ps.append(np.r_[p.detach().numpy()[:-1], abs(p.detach().numpy()[-1]) if sh else 0.0])
        return L_out[W], np.mean(ps, 0)

    uu, ix = np.unique(prog[W], return_inverse=True)
    I = np.random.default_rng(0).integers(0, len(uu), (5000, len(uu)))
    c_panel = np.bincount(ix)
    c_choice = np.bincount(ix, n_choices_panel[W])
    def ci_panel(e):
        s = np.bincount(ix, e); z = s[I].sum(1) / c_panel[I].sum(1)
        return f'{e.mean():+.3f} [{np.percentile(z,2.5):+.3f}, {np.percentile(z,97.5):+.3f}]'
    def ci_choice(e):
        s = np.bincount(ix, e); z = s[I].sum(1) / c_choice[I].sum(1)
        return f'{e.sum()/n_choices_panel[W].sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]'

    print(f'\n--- {label} ({len(W)} split panels, {len(uu)} progs, {nA} agents, {int(n_choices_panel[W].sum())} choices, avg {n_choices_panel[W].mean():.1f} ch/panel) ---')
    specs = [
        ('ORIG: own+peers+sev',         [0, 1, 2]),
        ('ASYM: own+eq+lo+hi+sev',      [0, 3, 4, 5, 2]),
        ('ASYM+AVG: + -(s-mu)^2',       [0, 3, 4, 5, 2, 6]),
        ('ROLE+ASYM: + role_sev',       [0, 3, 4, 5] + list(range(8, 8 + nA))),
    ]
    for snm, fidx in specs:
        l0, p0 = run_spec(fidx, 0)
        l1, p1 = run_spec(fidx, 1)
        print(f'  {snm:24s} | no_pull={-l0.mean():.3f}/p ({-l0.sum()/n_choices_panel[W].sum():.4f}/ch) | +pull={-l1.mean():.3f}/p | gain/panel {ci_panel(l1-l0)} | gain/ch {ci_choice(l1-l0)} | sigma={p1[-1]:.2f}')

for d, label in DIRS:
    if 'plant' in d: continue
    test_scores_field(d, label)

print('\n=== 3. AUCALL.PY AUDIT: ROUND-BY-ROUND, SPLIT vs ALL, MEDIAN/MIN/MAX, FLOOR SATURATION ===')
for d, label in DIRS:
    s = collections.defaultdict(lambda: collections.defaultdict(list)); y = {}
    for f in glob.glob(R + d + '/coding/records*.jsonl'):
        for l in open(f):
            r = json.loads(l); v = (r.get('parsed') or {}).get('score') if isinstance(r.get('parsed'), dict) else None
            if r['phase'] == 'review' and isinstance(v, (int, float)) and 'plant' not in r['agent']:
                s[r['run']][r['t']].append(v)
    for l in open(R + d + '/coding/codeql_results.jsonl'):
        r = json.loads(l); y.setdefault(r['run'], r.get('n_alerts', 0) > 0)
    K = [k for k in s if k in y and 1 in s[k] and 5 in s[k]]
    v = np.array([y[k] for k in K])
    is_split = np.array([len(set(s[k][1])) > 1 for k in K])
    g1 = np.array([np.mean(s[k][1]) for k in K]); g5 = np.array([np.mean(s[k][5]) for k in K])
    m1 = np.array([np.median(s[k][1]) for k in K]); m5 = np.array([np.median(s[k][5]) for k in K])
    def auc(z, mask=None):
        if mask is not None: z, vv = z[mask], v[mask]
        else: vv = v
        if vv.sum() in (0, len(vv)): return float('nan')
        a, b = z[~vv], z[vv]
        return float((a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean())
    print(f'  {label:28s} n={len(K):3d} (splits={is_split.sum():3d}) flag={v.sum():3d} | mean AUC r1={auc(g1):.3f}->r5={auc(g5):.3f} ({auc(g5)-auc(g1):+.3f}) | splits-only r1={auc(g1,is_split):.3f}->r5={auc(g5,is_split):.3f} | median r1={auc(m1):.3f}->r5={auc(m5):.3f} | floor(==1) r1={(g1==1).mean():.2f}->r5={(g5==1).mean():.2f} (flag r5={(g5[v]==1).mean():.2f}, clean r5={(g5[~v]==1).mean():.2f})')
