"""Audit of Claim 4: ideas19/q3.py Part B, laws18/drivers_clean.py, laws18/onepull.py."""
import os
import json, glob, collections, itertools, math
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R = f'{ROOT}/bf/healthcare_'
AZ = 'ABCDEFGHIJ'
P_PROT = 'blind_lab corridor_consults courtroom dissent_hearing evidence_board independent_audit mm_conference pairwise_tournament ranked_ballot sealed_appeals'.split()

print('=== 1. INSPECT DECISIONS.JSONL ROUND ORDERING, PROTOCOL vs PLURALITY, AND NONES FOR ALL 11 PROTOCOLS ===')
def inspect_proto(glob_pat, name):
    path = glob.glob(R + glob_pat + '/panel/decisions.jsonl')[0]
    by_run = collections.defaultdict(list)
    for l in open(path):
        r = json.loads(l)
        by_run[r['run']].append(r)
    unsorted = 0; max_rounds = collections.Counter()
    last_proto_none = 0; last_plur_none = 0; last_both_none = 0
    proto_diff_plur = 0; used_fallback = 0
    for run, rows in by_run.items():
        rds = [r['round'] for r in rows]
        if rds != sorted(rds): unsorted += 1
        max_rounds[max(rds)] += 1
        last = rows[-1]
        d = last['decisions']
        pr, pl = d.get('protocol'), d.get('plurality')
        if pr is None: last_proto_none += 1
        if pl is None: last_plur_none += 1
        if pr is None and pl is None: last_both_none += 1
        if pr is None and pl is not None: used_fallback += 1
        if pr is not None and pl is not None and pr != pl: proto_diff_plur += 1
    print(f'  {name:20s}: runs={len(by_run)} unsorted={unsorted} max_rds={dict(max_rounds)} last_proto_none={last_proto_none} fallback_to_plur={used_fallback} both_none={last_both_none} pr!=pl={proto_diff_plur}')

inspect_proto('vanilla_debate_confirm200x2_2*', 'debate')
for p in P_PROT:
    inspect_proto(f'vanilla_{p}_200x2_*', p)

print('\n=== 2. ONE-PULL: CHECK None == None IN AGREEMENT AND MISSING DECISIONS IN ACCURACY ===')
def read_onepull(g):
    L0, L1, gold = {}, {}, {}
    for l in open(glob.glob(g + '/panel/decisions.jsonl')[0]):
        r = json.loads(l); d = r['decisions']; gold[r['run']] = r['gold']
        if r['round'] == 0: L0[r['run']] = [r['labels'][f'a{i}'] for i in range(1,5)]
        L1[r['run']] = d.get('protocol') or d.get('plurality')
    return L0, L1, gold

f0, deb, gold = read_onepull(R + 'vanilla_debate_confirm200x2_2*')
F = {'debate': deb}
for p in P_PROT:
    a, b, _ = read_onepull(R + f'vanilla_{p}_200x2_*')
    assert a == f0
    F[p] = b
S = [k for k in f0 if None not in f0[k] and len(set(f0[k])) > 1]
print(f'Splits={len(S)}')
for n in F:
    n_none = sum(F[n][k] is None for k in S)
    n_novel = sum(F[n][k] is not None and F[n][k] not in f0[k] for k in S)
    if n_none or n_novel:
        print(f'  {n:20s}: None={n_none}, valid_novel={n_novel}, total_dropped_in_drivers={n_none+n_novel}')

prs = list(itertools.combinations(P_PROT, 2))
both_none = sum(F[a][k] is None and F[b][k] is None for k in S for a, b in prs)
one_none = sum((F[a][k] is None) != (F[b][k] is None) for k in S for a, b in prs)
print(f'In 45 pairs x {len(S)} splits ({45*len(S)} pair-splits): both_None={both_none}, one_None={one_none}')
m_orig = np.mean([[F[a][k] == F[b][k] for k in S] for a, b in prs], 0)
m_clean = np.array([np.mean([F[a][k] == F[b][k] for a, b in prs if F[a][k] is not None and F[b][k] is not None]) for k in S])
print(f'Agreement: orig={m_orig.mean():.4f}, clean(drop None)={m_clean.mean():.4f}')

# Check debate's missing decisions: why is debate None on splits?!
for k in S:
    if deb[k] is None:
        # inspect all rounds of debate for k
        path = glob.glob(R + 'vanilla_debate_confirm200x2_2*/panel/decisions.jsonl')[0]
        rows = [json.loads(l) for l in open(path) if json.loads(l)['run'] == k]
        print(f'  Debate None on {k}: last round={rows[-1]["round"]}, labels={rows[-1]["labels"]}, decisions={rows[-1]["decisions"]}')

# Check onepull accuracy if ties in debate are credited fairly (1/k) instead of None=0!
path_deb = glob.glob(R + 'vanilla_debate_confirm200x2_2*/panel/decisions.jsonl')[0]
deb_last_labels = {}
for l in open(path_deb):
    r = json.loads(l)
    deb_last_labels[r['run']] = [r['labels'].get(f'a{i}') for i in range(1,5)]
def top(h):
    c = collections.Counter(x for x in h if x); mx = max(c.values()); return [o for o in c if c[o] == mx]
ac_deb_orig = np.array([deb[k] == gold[k] for k in S], float)
ac_deb_tiecredit = np.array([(gold[k] in top(deb_last_labels[k])) / len(top(deb_last_labels[k])) for k in S], float)
ac_pool = np.array([(gold[k] in top([F[n][k] for n in F])) / len(top([F[n][k] for n in F])) for k in S], float)
print(f'Debate acc: orig(None=0)={ac_deb_orig.mean():.4f}, with fair tie credit={ac_deb_tiecredit.mean():.4f}, pool of 11={ac_pool.mean():.4f}')

# Also check onepull sim() with mask_cur=True!
rng = np.random.default_rng(0)
def sim_onepull(pars, shared, mask_cur, reps=400, n=11):
    k1, c1, k2, c2, ta, s = pars; ag = np.zeros(len(S)); acc = np.zeros(len(S)); pool = np.zeros(len(S))
    for z, k in enumerate(S):
        O = sorted(set(f0[k])); K = len(O); g = np.array([o == gold[k] for o in O])
        e = s * rng.normal(size=(reps, 1 if shared else n, K)) + ta * g
        e = np.broadcast_to(e, (reps, n, K))
        a = np.tile([O.index(x) for x in f0[k]], (reps, n, 1)); C0 = np.eye(K)[a].sum(2)
        for t in range(5):
            H = np.eye(K)[a]; cnts = H.sum(2, keepdims=True); kk, cc = (k1, c1) if t == 0 else (k2, c2)
            v = kk * H + cc * (cnts - H) + e[:, :, None]
            if mask_cur: v = np.where(cnts > 0, v, -1e9)
            a = (v + rng.gumbel(size=v.shape)).argmax(3)
        C = np.eye(K)[a].sum(2) + 1e-2 * C0 + 1e-4 * rng.random((reps, n, K))
        w = C.argmax(2); W = np.eye(K)[w].sum(1)
        ag[z] = ((W * (W - 1)).sum(1) / (n * (n - 1))).mean()
        acc[z] = g[w].mean(); pool[z] = g[(W + 1e-3 * rng.random(W.shape)).argmax(1)].mean()
    return ag.mean(), acc.mean(), pool.mean()

for mc in (False, True):
    a1, a2, a3 = sim_onepull((1.49, 1.42, .91, 1.03, .83, 1.46), True, mc)
    b1, b2, b3 = sim_onepull((1.16, 1.11, .79, .89, .39, 0), False, mc)
    print(f'onepull sim (mask_cur={int(mc)}): shared ag={a1:.3f} acc={a2:.3f} pool={a3:.3f} | nopull ag={b1:.3f} acc={b2:.3f} pool={b3:.3f}')

print('\n=== 3. Q3.PY PART B: RIGHT-ANSWER WEIGHT AFTER POPULARITY — ATTENUATION, NONLINEARITY, ALL OPTIONS, SAMPLE SIZE ===')
def rd(n):
    L = collections.defaultdict(dict); G = {}
    for l in open(glob.glob(R + n)[0] + '/panel/decisions.jsonl'):
        r = json.loads(l); L[r['run']][r['round']] = r['labels']; G[r['id']] = r['gold']
    return L, G
v1, G = rd('vanilla_debate_confirm200x2_2*/')
v2, _ = rd('vanilla_debate_confirm_repeat2_200x2_2*/')
sc, _ = rd('sc20_vote_confirm200x2_2*/')
qs = sorted(G)
fr_all = collections.defaultdict(list)
for k in sc: fr_all[k.split('#')[0]] += [x for a, x in sc[k][0].items() if x and a not in ('a1','a2','a3','a4')]

# Also collect all 12 prompts r0 samples (excluding vanilla_debate_confirm200x2 itself!) for an even larger independent sample!
other_prompt_names = ['prompt_ac_greedy_debate_confirm200x2_2*/'] + [
    f'r0_{n}_200x2_2*/' for n in 'eliminate_to_two evidence_only if_wrong three_correct trap_half two_correct_distinct two_correct_duel two_correct_keep_pool two_correct_pro_con two_probabilities'.split()
]
fr_prompts = collections.defaultdict(list)
for nm in other_prompt_names:
    L, _ = rd(nm)
    for k in L:
        fr_prompts[k.split('#')[0]] += [x for x in L[k][0].values() if x]

# Load true number of options per question
QOPTS = {}
for l in open(f'{ROOT}/data/src/healthcare/data.jsonl'):
    x = json.loads(l); inp = x['input']; opts = None
    for k, v in inp.items():
        if isinstance(v, dict) and 'A' in v: opts = sorted(v.keys()); break
        if k.lower() in ('options', 'choices') and isinstance(v, list): opts = list('ABCDEFGHIJ'[:len(v)]); break
    QOPTS[str(x['id'])] = opts

runs_v = []
for tag, V in (('v1', v1), ('v2', v2)):
    for k in sorted(V):
        H = [[V[k][t].get(f'a{i}') for i in range(1,5)] for t in range(6)]
        if None not in H[0] and len(set(H[0])) > 1:
            runs_v.append((k.split('#')[0], f'{tag}:{k}', H))
# Other runs' H[0] for leave-one-run-out larger sample!
other_h0 = {}
for idx, (q, rk, H) in enumerate(runs_v):
    other_h0[rk] = [x for j, (q2, rk2, H2) in enumerate(runs_v) if q2 == q and j != idx for x in H2[0]]

def cl(X, M, y, l=.001):
    def f(p):
        u = np.where(M > 0, X @ p, -1e9); u = u - u.max(1, keepdims=True)
        e = np.exp(u); s = e.sum(1); Pp = e / s[:, None]; r = np.arange(len(y))
        return -(u[r, y] - np.log(s)).mean() + l*(p @ p), -(X[r, y] - (Pp[..., None]*X).sum(1)).mean(0) + 2*l*p
    return minimize(f, np.zeros(X.shape[2]), jac=True, method='BFGS').x

def test_q3b(name, pop_fn, all_opts=False, extra_feats=False):
    row = []
    Kmax = 10 if all_opts else 4
    for q, rk, H in runs_v:
        O = sorted(set(QOPTS[q]) | set(H[0])) if all_opts else sorted(set(H[0]))
        p_vec = pop_fn(q, rk, O)
        mx_p = max(p_vec)
        for i in range(4):
            if H[1][i] in O:
                feats = []
                for j, o in enumerate(O):
                    lp = math.log(p_vec[j])
                    base_f = [H[0][i] == o, sum(H[0][z] == o for z in range(4) if z != i), o == G[q], lp]
                    if extra_feats:
                        base_f += [p_vec[j], float(p_vec[j] >= mx_p - 1e-12), lp**2]
                    feats.append(base_f)
                row.append((q, feats, O.index(H[1][i])))
    nf = len(row[0][1][0])
    X = np.zeros((len(row), Kmax, nf)); M = np.zeros((len(row), Kmax)); y = np.array([r[2] for r in row]); rq = np.array([r[0] for r in row])
    for z, r in enumerate(row): X[z, :len(r[1])] = r[1]; M[z, :len(r[1])] = 1
    p_est = cl(X, M, y)
    # Bootstrap by question
    uq = np.unique(rq); ro = {q: np.where(rq == q)[0] for q in uq}; rng_b = np.random.default_rng(0)
    B = np.array([cl(X[i], M[i], y[i]) for i in (np.concatenate([ro[q] for q in rng_b.choice(uq, len(uq))]) for _ in range(200))])
    c = lambda b: '[%.2f, %.2f]' % tuple(np.percentile(b, [2.5, 97.5]))
    print(f'  {name:44s} n={len(row):4d} | right={p_est[2]:.2f} {c(B[:,2])} | pop={p_est[3]:.2f} {c(B[:,3])} | peer={p_est[1]:.2f}')

# Correlation between right and log(pf) inside O
rs_corr = []; lp_corr = []
for q, rk, H in runs_v:
    O = sorted(set(H[0]))
    if G[q] in O:
        for o in O:
            rs_corr.append(float(o == G[q]))
            lp_corr.append(math.log((fr_all[q].count(o) + 0.5) / (len(fr_all[q]) + 5)))
print(f'  Corr(right, log_pf) among proposed options on splits with gold present: r={np.corrcoef(rs_corr, lp_corr)[0,1]:.3f}')
# Also mean log_pf for right vs wrong options
rs_arr, lp_arr = np.array(rs_corr), np.array(lp_corr)
print(f'  Mean log_pf: right={lp_arr[rs_arr==1].mean():.3f}, wrong={lp_arr[rs_arr==0].mean():.3f} (diff={lp_arr[rs_arr==1].mean()-lp_arr[rs_arr==0].mean():+.3f})')

test_q3b('ORIG: sc32 (+0.5/+5), O_r0', lambda q, rk, O: [(fr_all[q].count(o)+.5)/(len(fr_all[q])+5) for o in O])
test_q3b('sc8 subsample (+0.5/+5), O_r0', lambda q, rk, O: [(fr_all[q][:8].count(o)+.5)/(8+5) for o in O])
test_q3b('sc16 subsample (+0.5/+5), O_r0', lambda q, rk, O: [(fr_all[q][:16].count(o)+.5)/(16+5) for o in O])
test_q3b('sc32 + other_runs_H0 (n~44, +0.5)', lambda q, rk, O: [((fr_all[q]+other_h0[rk]).count(o)+.5)/(len(fr_all[q])+len(other_h0[rk])+5) for o in O])
test_q3b('sc32 + 11 other prompts (n~120, +0.5)', lambda q, rk, O: [((fr_all[q]+fr_prompts[q]).count(o)+.5)/(len(fr_all[q])+len(fr_prompts[q])+5) for o in O])
test_q3b('sc32, tiny smooth (+0.05/+0.5), O_r0', lambda q, rk, O: [(fr_all[q].count(o)+.05)/(len(fr_all[q])+.5) for o in O])
test_q3b('sc32, nonlinear pop (logp, p, istop, logp^2)', lambda q, rk, O: [(fr_all[q].count(o)+.5)/(len(fr_all[q])+5) for o in O], extra_feats=True)
test_q3b('sc32, ALL question options (no drop)', lambda q, rk, O: [(fr_all[q].count(o)+.5)/(len(fr_all[q])+5) for o in O], all_opts=True)
test_q3b('sc32 + 11 prompts + nonlinear pop', lambda q, rk, O: [((fr_all[q]+fr_prompts[q]).count(o)+.5)/(len(fr_all[q])+len(fr_prompts[q])+5) for o in O], extra_feats=True)

print('\n=== 4. DRIVERS_CLEAN.PY: CHECK ALL OPTIONS (NO DROPPING NOVEL ANSWERS) ===')
sc32 = {}
for l in open(glob.glob(R + 'sc20_vote_confirm200x2_2*')[0] + '/panel/decisions.jsonl'):
    r = json.loads(l); sc32.setdefault(r['id'], []).extend(x for a, x in r['labels'].items() if x and a not in ('a1','a2','a3','a4'))
q_S = np.array([k.split('#')[0] for k in S]); u_S, ix_S = np.unique(q_S, return_inverse=True)
rows_S = [np.where(ix_S == a)[0] for a in range(len(u_S))]
Z_all = np.zeros((len(S), 10, 6)); M_all = np.zeros((len(S), 10))
for z, k in enumerate(S):
    q = k.split('#')[0]; O = sorted(set(QOPTS[q]) | set(f0[k])); c = collections.Counter(sc32.get(q, [])); t = sum(c.values())
    for j, o in enumerate(O):
        Z_all[z, j] = [f0[k].count(o), f0[k][0]==o, f0[k][3]==o, (ord(o)-65)/9, math.log((c[o]+.5)/(t+5)), o==gold[k]]
        M_all[z, j] = 1
def fit_d(y, i):
    i = i[y[i] >= 0]; X, m, t = Z_all[i], M_all[i], y[i]
    def f(p):
        u = np.where(m > 0, X @ p, -1e9); u = u - u.max(1, keepdims=True)
        e = np.exp(u); s = e.sum(1); Pp = e / s[:, None]; r = np.arange(len(i))
        return -(u[r, t] - np.log(s)).mean() + .005*(p @ p), -(X[r, t] - (Pp[..., None]*X).sum(1)).mean(0) + .01*p
    return minimize(f, np.zeros(6), jac=True, method='BFGS').x
above0 = 0
for n in F:
    y = np.array([sorted(set(QOPTS[k.split('#')[0]]) | set(f0[k])).index(F[n][k]) if F[n][k] is not None and F[n][k] in (set(QOPTS[k.split('#')[0]]) | set(f0[k])) else -1 for k in S])
    p = fit_d(y, np.arange(len(S)))
    rng_d = np.random.default_rng(0)
    B = np.array([fit_d(y, np.concatenate([rows_S[a] for a in rng_d.integers(0, len(u_S), len(u_S))])) for _ in range(200)])
    lo, hi = np.percentile(B[:, 4], [2.5, 97.5])
    if lo > 0: above0 += 1
    print(f'  ALL_OPTS {n:20s} n={(y>=0).sum():3d} | votes {p[0]:+.2f} | pop {p[4]:+.2f} [{lo:+.2f}, {hi:+.2f}] | right {p[5]:+.2f} [{np.percentile(B[:,5],2.5):+.2f}, {np.percentile(B[:,5],97.5):+.2f}]')
print(f'  Popularity 95% CI > 0 in {above0}/11 protocols (all options included)')
