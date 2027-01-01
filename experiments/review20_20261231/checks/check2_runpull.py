"""Audit of Claim 2: ideas19/runpull.py and ideas19/q3.py Part D."""
import os
import json, glob, collections, itertools, math
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
R = f'{ROOT}/bf/healthcare_'
AZ = 'ABCDEFGHIJ'

def rd(n):
    L = collections.defaultdict(dict); D = collections.defaultdict(dict); G = {}
    for l in open(glob.glob(R + n)[0] + '/panel/decisions.jsonl'):
        r = json.loads(l)
        L[r['run']][r['round']] = r['labels']
        D[r['run']][r['round']] = r['decisions'].get('protocol') or r['decisions'].get('plurality')
        G[r['id']] = r['gold']
    return L, D, G

v1, d1, G = rd('vanilla_debate_confirm200x2_2*/')
v2, d2, _ = rd('vanilla_debate_confirm_repeat2_200x2_2*/')
sc, _, _ = rd('sc20_vote_confirm200x2_2*/')
qs = sorted(G)

print('=== 1. CHECK INDEPENDENCE OF v1, v2, AND sc20 ===')
print('Sample keys v1:', sorted(v1)[:4], 'len:', len(v1))
print('Sample keys v2:', sorted(v2)[:4], 'len:', len(v2))
print('Sample keys sc:', sorted(sc)[:4], 'len:', len(sc))
v1_by_q = collections.defaultdict(list); v2_by_q = collections.defaultdict(list); sc_by_q = collections.defaultdict(list)
for k in sorted(v1): v1_by_q[k.split('#')[0]].append((k, [v1[k][0].get(f'a{i}') for i in range(1,5)]))
for k in sorted(v2): v2_by_q[k.split('#')[0]].append((k, [v2[k][0].get(f'a{i}') for i in range(1,5)]))
for k in sorted(sc): sc_by_q[k.split('#')[0]].append((k, [sc[k][0].get(f'a{i}') for i in range(1,5)]))
runs = {
    'v1[0]': {q: v1_by_q[q][0][1] for q in qs},
    'v1[1]': {q: v1_by_q[q][1][1] for q in qs},
    'v2[0]': {q: v2_by_q[q][0][1] for q in qs},
    'v2[1]': {q: v2_by_q[q][1][1] for q in qs},
    'sc1-4[0]': {q: sc_by_q[q][0][1] for q in qs},
    'sc1-4[1]': {q: sc_by_q[q][1][1] for q in qs},
}
for a, b in itertools.combinations(runs, 2):
    exact_agent = np.mean([runs[a][q][i] == runs[b][q][i] for q in qs for i in range(4)])
    exact_4 = np.mean([runs[a][q] == runs[b][q] for q in qs])
    sp_q = [q for q in qs if len(set(runs[a][q])) > 1 or len(set(runs[b][q])) > 1]
    exact_sp = np.mean([runs[a][q][i] == runs[b][q][i] for q in sp_q for i in range(4)])
    print(f'  {a:9s} vs {b:9s}: agent_match={exact_agent:.3f} (on splits={exact_sp:.3f}) exact_vec4={exact_4:.3f}')

for nm, d_q in [('v1[0]', 0), ('v1[1]', 1), ('v2[0]', 0), ('v2[1]', 1)]:
    m58 = np.mean([runs[nm][q][i] == sc[sc_by_q[q][d_q][0]][0].get(f'a{i+5}') for q in qs for i in range(4)])
    print(f'  {nm:9s} vs sc[{d_q}] a5..a8: {m58:.3f}')

print('\n=== 2. CHECK TIES, NONES, AND FIRST-VOTE AGREEMENT IN RUNPULL.PY ===')
def cnt(h): return np.array([sum(x == o for x in h) for o in AZ], float)
W = []
for V in (v1, v2):
    for k in V:
        H = [[V[k][t].get(f'a{i}') for i in range(1,5)] for t in range(6)]
        if None not in H[0]: W.append((k.split('#')[0], H))
Rn = collections.defaultdict(list)
for q, H in W: Rn[q].append(H)
pr = [(q, a, b) for q in Rn for a, b in itertools.combinations(Rn[q], 2) if len(set(a[0])) > 1 and len(set(b[0])) > 1]
print(f'Total split pairs: {len(pr)} across {len({x[0] for x in pr})} questions')
none_r5 = sum(any(x is None for x in a[5]) or any(x is None for x in b[5]) for _, a, b in pr)
tie_r5_a = sum((cnt(a[5]) == cnt(a[5]).max()).sum() > 1 for _, a, b in pr)
tie_r5_and_r0 = sum(len([o for o in AZ if (cnt(a[5])[AZ.index(o)], cnt(a[0])[AZ.index(o)]) == max((cnt(a[5])[AZ.index(z)], cnt(a[0])[AZ.index(z)]) for z in AZ)]) > 1 for _, a, b in pr)
print(f'Pairs with None in H[5]: {none_r5}, pairs where a has tie in r5: {tie_r5_a}, tie in (r5, r0): {tie_r5_and_r0}')

top_alpha = lambda H: max(AZ, key=lambda o: (cnt(H[5])[AZ.index(o)], cnt(H[0])[AZ.index(o)]))
def top_dist(H, r=5):
    c = cnt(H[r])
    if r == 5:
        sc_ = c + 1e-3 * cnt(H[0])
    else:
        sc_ = c
    mx = sc_.max()
    t = (sc_ >= mx - 1e-9).astype(float)
    return t / t.sum()

m_alpha = np.array([top_alpha(a) == top_alpha(b) for _, a, b in pr], float)
m_randtie = np.array([(top_dist(a, 5) * top_dist(b, 5)).sum() for _, a, b in pr], float)
m_r0_randtie = np.array([(top_dist(a, 0) * top_dist(b, 0)).sum() for _, a, b in pr], float)
m_r0_alpha = np.array([max(AZ, key=lambda o: cnt(a[0])[AZ.index(o)]) == max(AZ, key=lambda o: cnt(b[0])[AZ.index(o)]) for _, a, b in pr], float)
print(f'Measured r5 agreement (runpull alpha tie-break): {m_alpha.mean():.3f}')
print(f'Measured r5 agreement (fair random tie-break):   {m_randtie.mean():.3f}')
print(f'Measured r0 (BEFORE DEBATE) agreement (alpha):   {m_r0_alpha.mean():.3f}')
print(f'Measured r0 (BEFORE DEBATE) agreement (random):  {m_r0_randtie.mean():.3f}')

# Also check using d1/d2 official protocol decision
# And check how many pairs are within v1 vs within v2 vs across v1-v2
print('\n=== 3. SIMULATIONS: MASK_CUR FIX, NO-PULL (SIGMA=0), POPULARITY-ONLY, RUN-LEVEL PULL ===')
fr = collections.defaultdict(list)
for k in sc: fr[k.split('#')[0]] += [x for a, x in sc[k][0].items() if x and a not in ('a1','a2','a3','a4')]
pf = {q: np.array([(fr[q].count(o) + .5) / (len(fr[q]) + 5) for o in AZ]) for q in qs}

def sim_variants(pars, mode, mask_cur=False, rand_tie=False, theta_pop=0.0):
    rng = np.random.default_rng(0)
    k1, c1, k2, c2, tau, sig = pars
    o_vals = []
    for q, a, b in pr:
        O = sorted(set(a[0]) | set(b[0]))
        g = np.array([x == G[q] for x in O], float)
        lp = np.array([math.log(pf[q][AZ.index(x)]) for x in O], float)
        def mk_e():
            return sig * rng.normal(size=(300, len(O))) + tau * g + theta_pop * lp
        e1 = mk_e()
        e2 = e1 if mode == 'shared' else mk_e()
        def go(h, e):
            aa = np.tile(np.array([O.index(x) for x in h]), (len(e), 1))
            C0 = np.eye(len(O))[aa].sum(1)
            for t in range(5):
                H = np.eye(len(O))[aa]
                cnts = H.sum(1, keepdims=True)  # (300, 1, K)
                kk, cc = (k1, c1) if t == 0 else (k2, c2)
                u = kk * H + cc * (cnts - H) + e[:, None]
                if mask_cur:
                    u = np.where(cnts > 0, u, -1e9)
                else:
                    u = np.where((C0 > 0)[:, None], u, -1e9)
                aa = (u + rng.gumbel(size=u.shape)).argmax(2)
            score = np.eye(len(O))[aa].sum(1) + 1e-3 * C0
            if rand_tie:
                score = score + 1e-6 * rng.random(score.shape)
            return score.argmax(1)
        o_vals.append((go(a[0], e1) == go(b[0], e2)).mean())
    return np.mean(o_vals)

P_sh = (1.49, 1.42, 0.91, 1.03, 0.83, 1.46)
P_ind = (1.16, 1.11, 0.79, 0.89, 0.39, 0.0)
print(f'ORIG runpull shared  (mask_cur=F, alpha): {sim_variants(P_sh, "shared", False, False):.3f}')
print(f'ORIG runpull redrawn (mask_cur=F, alpha): {sim_variants(P_sh, "redrawn", False, False):.3f}')
print(f'FIX  runpull shared  (mask_cur=T, rand):  {sim_variants(P_sh, "shared", True, True):.3f}')
print(f'FIX  runpull redrawn (mask_cur=T, rand):  {sim_variants(P_sh, "redrawn", True, True):.3f}')
print(f'INDEP (sigma=0)      (mask_cur=F, alpha): {sim_variants(P_ind, "redrawn", False, False):.3f}')
print(f'INDEP (sigma=0)      (mask_cur=T, rand):  {sim_variants(P_ind, "redrawn", True, True):.3f}')
# Popularity-only (no hidden pull, using q3.py part B weights: own~1.1, peer~0.90, right~0.51, pop~0.35)
P_pop = (1.10, 0.90, 0.75, 0.85, 0.51, 0.0)
print(f'POP-ONLY (th=0.35,sg=0) (mask_cur=T):     {sim_variants(P_pop, "redrawn", True, True, theta_pop=0.35):.3f}')
print(f'POP-ONLY (th=0.50,sg=0) (mask_cur=T):     {sim_variants(P_pop, "redrawn", True, True, theta_pop=0.50):.3f}')

print('\n=== 4. CHECK Q3.PY PART D FOR MISSING DECISIONS (None == None BUG!) ===')
P_prot = 'blind_lab corridor_consults courtroom dissent_hearing evidence_board independent_audit mm_conference pairwise_tournament ranked_ballot sealed_appeals'.split()
F = {'debate': {k: d1[k][5] for k in d1}}
for p in P_prot:
    _, d, _ = rd(f'vanilla_{p}_200x2_*/')
    F[p] = {k: d[k][max(d[k])] for k in d}
sp = {k for k in v1 if len({x for x in v1[k][0].values() if x}) > 1}
bq = [q for q in qs if f'{q}#t0' in sp and f'{q}#t1' in sp]
N = list(F)
nones_per_prot = {n: sum(F[n][q+t] is None for q in bq for t in ('#t0','#t1')) for n in N}
print('Missing (None) decisions in q3.py Part D (out of 2*72=144):', {k: v for k, v in nones_per_prot.items() if v > 0})
both_none_sm = sum(F[n][q+'#t0'] is None and F[n][q+'#t1'] is None for q in bq for n in N)
both_none_df = sum(F[a][q+'#t0'] is None and F[b][q+'#t1'] is None for q in bq for a in N for b in N if a != b)
both_none_sr = sum(F[a][q+t] is None and F[b][q+t] is None for q in bq for a, b in itertools.combinations(N, 2) for t in ('#t0','#t1'))
print(f'Both-None pairs counted as True: sm={both_none_sm}, df={both_none_df}, sr={both_none_sr}')
# Recompute sm, df, sr excluding None pairs
sm_clean = [np.mean([F[n][q+'#t0']==F[n][q+'#t1'] for n in N if F[n][q+'#t0'] is not None and F[n][q+'#t1'] is not None]) for q in bq]
df_clean = [np.mean([F[a][q+'#t0']==F[b][q+'#t1'] for a in N for b in N if a!=b and F[a][q+'#t0'] is not None and F[b][q+'#t1'] is not None]) for q in bq]
sr_clean = [np.mean([F[a][q+t]==F[b][q+t] for a,b in itertools.combinations(N,2) for t in ('#t0','#t1') if F[a][q+t] is not None and F[b][q+t] is not None]) for q in bq]
print(f'Clean (drop None): sm={np.mean(sm_clean):.3f}, df={np.mean(df_clean):.3f}, sr={np.mean(sr_clean):.3f}, sm-df={np.mean(np.array(sm_clean)-np.array(df_clean)):+.3f}')
