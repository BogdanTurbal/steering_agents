"""Comprehensive audit of Claim 1: shared.py, field.py, emerge.py."""
import json, collections, hashlib, math, os
import numpy as np
from scipy.optimize import minimize

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
A = json.load(open(f'{L18}/all.json'))
G = A['gold']

print('=== 1. ALL.JSON STRUCTURE & DUPLICATES ===')
for M in ('Qwen4', 'Qwen3.8'):
    debs = [w for w in A['deb'] if w['model'] == M and w['plain']]
    qs = collections.Counter(w['q'] for w in debs)
    splits = [w for w in debs if None not in w['H'][0] and len(set(w['H'][0])) > 1]
    qs_sp = collections.Counter(w['q'] for w in splits)
    print(f'{M}: total plain={len(debs)}, unique q={len(qs)}, max runs/q={max(qs.values())}, dist runs/q={dict(collections.Counter(qs.values()))}')
    print(f'   splits={len(splits)}, unique q={len(qs_sp)}, dist runs/q={dict(collections.Counter(qs_sp.values()))}')
    # Check early stopping, unanimity breaking, novel & revived answers
    unanim_cont = 0; unanim_break = 0
    tot_moves = 0; novel_not_in_cur = 0; revived_from_r0 = 0; brand_new = 0
    for w in splits:
        H = w['H']
        r0 = set(H[0])
        for t in range(len(H) - 1):
            cur, nxt = H[t], H[t+1]
            if None in cur: continue
            if len(set(cur)) == 1:
                unanim_cont += 1
                if any(x is not None and x != cur[0] for x in nxt):
                    unanim_break += 1
                continue
            for i in range(4):
                if nxt[i] is None: continue
                tot_moves += 1
                if nxt[i] not in cur:
                    novel_not_in_cur += 1
                    if nxt[i] in r0: revived_from_r0 += 1
                    else: brand_new += 1
    print(f'   unanimous rounds that continue: {unanim_cont}, broke unanimity: {unanim_break}')
    print(f'   non-unanim moves: {tot_moves}, not in cur: {novel_not_in_cur} (revived from r0: {revived_from_r0}, brand new: {brand_new})')

print('\n=== 2. EMERGE.PY: BUG CHECK (0-VOTE OPTIONS KEPT ALIVE & UNANIMITY NOT ABSORBING) ===')
import sys
sys.path.insert(0, L18)
import common

PR = {'Qwen4': (1.92, 1.79, 1.34, 1.17, .83, 1.19), 'Qwen3.8': (1.49, 1.42, .91, 1.03, .83, 1.46)}
PI = {'Qwen4': (1.42, 1.34, 1.16, 1.02, .56, 0), 'Qwen3.8': (1.16, 1.11, .79, .89, .39, 0)}

def simulate_emerge(D, P, rep, mask_cur=False, stop_unanim=False):
    rng = np.random.default_rng(0)
    out = []; E = {}
    revivals = 0; unan_breaks = 0; total_late = 0
    for r in range(rep):
        for w in D:
            k1, c1, k2, c2, ta, s = P[w['model']]
            O = sorted(set(w['H'][0]))
            g = G[w['q']]
            key = (w['q'], r)
            f = E.setdefault(key, {})
            e = np.array([f.setdefault(o, s * rng.normal()) + ta * (o == g) for o in O])
            H = [[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a = np.array(H[-1])
                if stop_unanim and len(set(a.tolist())) == 1:
                    H.append(a.tolist())
                    continue
                k, c = (k1, c1) if t == 0 else (k2, c2)
                on = np.eye(len(O))[a]
                cnts = on.sum(0)
                u = k * on + c * (cnts - on) + e
                if mask_cur:
                    u = np.where(cnts > 0, u, -1e9)
                nxt = (u + rng.gumbel(size=u.shape)).argmax(1).tolist()
                if t > 0:
                    total_late += 4
                    if len(set(a.tolist())) == 1 and len(set(nxt)) > 1:
                        unan_breaks += 1
                    for x in nxt:
                        if cnts[x] == 0:
                            revivals += 1
                H.append(nxt)
            out.append(dict(q=w['q'], H=[[O[i] for i in h] for h in H]))
    return out, revivals, unan_breaks, total_late

def feats(D):
    R = []
    for w in D:
        H = w['H']
        for t in range(1, len(H) - 1):
            a, b, p = H[t], H[t+1], H[t-1]
            if None in a or None in b or len(set(a)) == 1: continue
            O = sorted(set(a))
            for i in range(4):
                if b[i] not in O: continue
                held = 0
                for u in range(t - 1, -1, -1):
                    if H[u][i] == a[i]: held += 1
                    else: break
                R.append((w['q'], [[a[i]==o, sum(a[j]==o for j in range(4) if j!=i),
                                    a.count(o)-p.count(o), H[0].count(o), held*(a[i]==o), H[0][i]==o]
                                   for o in O], O.index(b[i])))
    X = np.zeros((len(R), 5, 6)); y = np.zeros((len(R), 5)); m = np.zeros((len(R), 5))
    for z, (q, f, j) in enumerate(R): X[z, :len(f)] = f; m[z, :len(f)] = 1; y[z, j] = 1
    return dict(X=X, y=y, m=m, q=np.array([r[0] for r in R]))

ef = {'momentum': 2, 'first-round votes': 3, 'inertia of an agent': 4, 'anchor to own first': 5}
def measure(D):
    d = feats(D); al = np.arange(len(d['q'])); r = {}
    for n, c in ef.items():
        s = lambda p, X: p[0]*X[...,0] + p[1]*X[...,1] + p[2]*X[...,c]
        p = common.fit(s, [1., 1., 0.], d, al, tries=1)
        r[n] = p[2]
    H = [(w['H'] + [w['H'][-1]]*6)[:6] for w in D]
    r['agree'] = [round(float(np.mean([sum(h[t][i]==h[t][j] for i in range(4) for j in range(i))/6 for h in H])), 2) for t in range(6)]
    r['change'] = [round(float(np.mean([h[t][i]!=h[t+1][i] for h in H for i in range(4)])), 2) for t in range(5)]
    return r

for M in ('Qwen4', 'Qwen3.8'):
    D = [w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0]
         and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]
    print(f'\n--- {M} ({len(D)} splits) ---')
    m_real = measure(D)
    print('  REAL:', {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in m_real.items()})
    for label, P, mc, su in [
        ('ORIG field (unmasked)', PR, False, False),
        ('FIXED field (mask_cur)', PR, True, True),
        ('ORIG indep (unmasked)', PI, False, False),
        ('FIXED indep (mask_cur)', PI, True, True),
    ]:
        simD, rev, ub, tot = simulate_emerge(D, P, 8, mask_cur=mc, stop_unanim=su)
        ms = measure(simD)
        print(f'  {label:24s} revivals={rev}/{tot} unan_breaks={ub} | mom={ms["momentum"]:+.2f} r0v={ms["first-round votes"]:+.2f} iner={ms["inertia of an agent"]:+.2f} anch={ms["anchor to own first"]:+.2f} | chg={ms["change"]} agr={ms["agree"]}')

print('\n=== 3. FIELD.PY DATA CONTAMINATION CHECK ===')
# Check how many Qwen4 questions in field.py have fresh samples vs ONLY A['first'] (the debate's own r0)
fresh_q = set()
for l in open(f'{ROOT}/experiments/split155_20261230/judge.jsonl'):
    x = json.loads(l); k = x['key'].split('|')
    if k[0] == 'fresh' and (x.get('parsed') or {}).get('label'):
        fresh_q.add(k[1])
first_q = {w['q'] for w in A['first']}
firm_q = {w['q'] for w in A['firm'] if len(set(w['l0'])) > 1}
print(f'Qwen4: first_q={len(first_q)}, firm_q(splits)={len(firm_q)}, fresh_q={len(fresh_q)}, firm_q in fresh_q={len(firm_q & fresh_q)}')
# Check Qwen3.8 overlap between samples.json and deb H[0]
sc = json.load(open(f'{L18}/samples.json'))
deb3 = [w for w in A['deb'] if w['model'] == 'Qwen3.8' and w['plain'] and None not in w['H'][0]]
print(f'Qwen3.8: samples.json questions={len(sc)}, avg samples/q={np.mean([len(v) for v in sc.values()]):.1f}, plain deb={len(deb3)}')
