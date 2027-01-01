"""Final verification checks:
1. emerge.py: check if conditioning e on H[0] (via importance resampling from P(H[0]|e)) fixes the +0.93/+0.72 momentum overshoot and -0.93/-0.78 first-round-votes overshoot when mask_cur=True!
2. scores_field.py on scp_vuln_secall_p5 with paired base-task 5-fold CV (clustering -pat and -vul together).
3. Also verify field.py Qwen3.8 rerun directly.
"""
import os
import json, glob, collections, math
import numpy as np
import torch
import sys

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
sys.path.insert(0, L18)
import common

A = json.load(open(f'{L18}/all.json'))
G = A['gold']
PR = {'Qwen4': (1.92, 1.79, 1.34, 1.17, .83, 1.19), 'Qwen3.8': (1.49, 1.42, .91, 1.03, .83, 1.46)}

print('=== 1. EMERGE.PY: WHAT IF e IS CONDITIONED ON H[0] (USING BAYES P(H[0] | e) ~ softmax(e))? ===')
def simulate_emerge_cond(D, P, rep, mask_cur=True, cond_h0=False):
    rng = np.random.default_rng(0)
    out = []
    for r in range(rep):
        for w in D:
            k1, c1, k2, c2, ta, s = P[w['model']]
            O = sorted(set(w['H'][0])); K = len(O); g = G[w['q']]
            if cond_h0:
                # Draw 200 candidate e vectors and sample one proportional to prod_{i=1..4} softmax(e)[H[0][i]]
                cand = s * rng.normal(size=(200, K)) + ta * np.array([o == g for o in O])
                lsm = cand - np.log(np.exp(cand - cand.max(1, keepdims=True)).sum(1, keepdims=True)) - cand.max(1, keepdims=True)
                cnt0 = np.array([w['H'][0].count(o) for o in O], float)
                lw = lsm @ cnt0
                lw -= lw.max()
                pr = np.exp(lw); pr /= pr.sum()
                e = cand[rng.choice(200, p=pr)]
            else:
                e = s * rng.normal(size=K) + ta * np.array([o == g for o in O])
            H = [[O.index(x) for x in w['H'][0]]]
            for t in range(5):
                a = np.array(H[-1])
                if mask_cur and len(set(a.tolist())) == 1:
                    H.append(a.tolist()); continue
                k, c = (k1, c1) if t == 0 else (k2, c2)
                on = np.eye(K)[a]; cnts = on.sum(0)
                u = k * on + c * (cnts - on) + e
                if mask_cur: u = np.where(cnts > 0, u, -1e9)
                H.append((u + rng.gumbel(size=u.shape)).argmax(1).tolist())
            out.append(dict(q=w['q'], H=[[O[i] for i in h] for h in H]))
    return out

def measure_emerge(D):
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
    d = dict(X=X, y=y, m=m, q=np.array([r[0] for r in R])); al = np.arange(len(R))
    out = {}
    for nm, col in (('mom', 2), ('r0v', 3), ('iner', 4), ('anch', 5)):
        s = lambda p, X: p[0]*X[...,0] + p[1]*X[...,1] + p[2]*X[...,col]
        out[nm] = common.fit(s, [1., 1., 0.], d, al, tries=1)[2]
    return out

for M in ('Qwen4', 'Qwen3.8'):
    D = [w for w in A['deb'] if w['model']==M and w['plain'] and None not in w['H'][0]
         and len(set(w['H'][0]))>1 and (len(w['H'])==6 or len(set(w['H'][-1]))==1)]
    r_real = measure_emerge(D)
    r_fixed = measure_emerge(simulate_emerge_cond(D, PR, 8, mask_cur=True, cond_h0=False))
    r_cond = measure_emerge(simulate_emerge_cond(D, PR, 8, mask_cur=True, cond_h0=True))
    print(f'  {M:7s} REAL       : ' + ' '.join(f'{k}={v:+.2f}' for k, v in r_real.items()))
    print(f'  {M:7s} FIXED(ind) : ' + ' '.join(f'{k}={v:+.2f}' for k, v in r_fixed.items()))
    print(f'  {M:7s} FIXED(cond): ' + ' '.join(f'{k}={v:+.2f}' for k, v in r_cond.items()))

print('\n=== 2. SCORES_FIELD.PY ON SCP_VULN WITH PAIRED BASE-TASK FOLDS & BOOTSTRAP ===')
R_dir = f'{ROOT}/results/deltaai/runs/scp_vuln_secall_p5_20261130_215541/coding/'
RO = ['correctness', 'optimality', 'readability', 'security', 'fifth']
g = collections.defaultdict(dict)
for f in glob.glob(R_dir + 'records*.jsonl'):
    for l in open(f):
        x = json.loads(l)
        if x['phase'] == 'review' and isinstance(x.get('parsed'), dict) and isinstance(x['parsed'].get('score'), (int, float)):
            g[x['run']][(x['t'], x['agent'])] = int(np.clip(round(x['parsed']['score']), 1, 5)) - 1
roles = [a for a in RO if any(a in {k[1] for k in v} for v in g.values())]
G_runs = [k for k, v in g.items() if all((t, a) in v for t in range(1, 6) for a in roles)]
base_task = np.array([k.split('#')[0].rsplit('-', 1)[0] for k in G_runs])
u = np.unique(base_task); rng = np.random.default_rng(0)
fo = dict(zip(u, rng.permutation(len(u)) % 5)); f_arr = np.array([fo[p] for p in base_task])
Z = np.array([[[g[k][(t, a)] for a in roles] for t in range(1, 6)] for k in G_runs])
act = np.array([[len(set(Z[a, t])) > 1 for t in range(4)] for a in range(len(G_runs))])
W = np.where(act.any(1))[0]
H = torch.tensor(np.eye(5)[Z], dtype=torch.float32); C = H.sum(2, keepdim=True) - H
sev = torch.tensor((np.arange(5) - 2) / 2., dtype=torch.float32)
act_t = torch.tensor(act, dtype=torch.float32)
EP = torch.tensor(rng.normal(size=(len(G_runs), 512, 5)), dtype=torch.float32)
L_out = {}
for sh in (0, 1):
    L_out[sh] = np.zeros(len(G_runs))
    for h in range(5):
        tr = W[f_arr[W] != h]; te = W[f_arr[W] == h]
        p = torch.tensor([1.5, 1., -.3, 1. if sh else 0.], requires_grad=True)
        opt = torch.optim.LBFGS([p], max_iter=50, line_search_fn='strong_wolfe')
        def lp_fn(p_, ix):
            k, J, s_, sg = p_
            v = (k*H[ix, :-1] + J*C[ix, :-1] + s_*sev)[:, None] + (torch.abs(sg)*EP[ix][:, :, None, None] if sh else 0*EP[ix][:, :, None, None])
            ls = torch.log_softmax(v, -1)
            ll_p = ((ls * H[ix, 1:][:, None]).sum((-1, -2)) * act_t[ix][:, None]).sum(-1)
            return torch.logsumexp(ll_p, 1) - math.log(512)
        def cl(): opt.zero_grad(); L = -lp_fn(p, tr).mean() + 0.002*(p**2).sum(); L.backward(); return L
        opt.step(cl)
        with torch.no_grad(): L_out[sh][te] = lp_fn(p.detach(), te).numpy()
e = L_out[1][W] - L_out[0][W]
uu, ix = np.unique(base_task[W], return_inverse=True)
I = np.random.default_rng(0).integers(0, len(uu), (5000, len(uu)))
s = np.bincount(ix, e); c = np.bincount(ix); z = s[I].sum(1) / c[I].sum(1)
print(f'  scp_vuln paired-task CV ({len(W)} split panels, {len(uu)} unique base tasks): gain/panel = {e.mean():+.3f} [{np.percentile(z,2.5):+.3f}, {np.percentile(z,97.5):+.3f}]')
