"""Audit of field.py: prove lone contamination on Qwen4 (solo re-check leaks unseen peers) and Qwen3.8 (sc20 a1..a4 + deb H[0])."""
import os
import json, glob, collections, hashlib, math
import numpy as np
import torch

torch.set_num_threads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../..'))
L18 = f'{ROOT}/experiments/laws18_20261231'
A = json.load(open(f'{L18}/all.json'))
G = A['gold']
R_bf = f'{ROOT}/bf/healthcare_'

print('=== 1. FIELD.PY QWEN3.8: CLEAN LONE vs CONTAMINATED LONE ===')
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
    al = np.full((len(qs), KO), .05)
    LP_det = np.zeros((len(qs), KO), np.float32)
    for q in qs:
        tot = sum(lone[q].values())
        for j, o in enumerate(opt[q]):
            al[qx[q], j] += lone[q][o]
            LP_det[qx[q], j] = math.log((lone[q][o] + 0.5) / (tot + 5.0))
    LP = torch.tensor(np.log(np.maximum(rng.gamma(np.repeat(al[:, None], R, 1)), 1e-12)), dtype=torch.float32)
    LP = LP - LP.mean(2, keepdim=True)
    LP_det_t = torch.tensor(LP_det)[:, None, :].expand(len(qs), R, KO).clone()
    EPS = torch.tensor(rng.normal(size=(len(qs), R, KO)), dtype=torch.float32)
    RT = torch.tensor([[float(j < len(opt[q]) and opt[q][j] == G[q]) for j in range(KO)] for q in qs])
    cnt = torch.bincount(qi, minlength=len(qs)).float()
    fold_id = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 4 for q in qs])

    for use_det in (False, True):
        lp_use = LP_det_t if use_det else LP
        gains = {nm: np.zeros(len(qs)) for nm in ('no_field', 'pop+right', 'pull+right', 'all_three')}
        p_all = []
        for fd in range(4):
            tst = torch.tensor(fold_id == fd)
            w_tr = (~tst).float()
            for nm, use in (('no_field', (0,0,0)), ('pop+right', (1,0,1)), ('pull+right', (0,1,1)), ('all_three', (1,1,1))):
                p = torch.tensor([1.5, 1.3, 1., 1., .3, .8, .5], requires_grad=True)
                o = torch.optim.LBFGS([p], max_iter=30, line_search_fn='strong_wolfe', tolerance_change=1e-6)
                def ll_fn(p):
                    k1, c1, k2, c2, th, sg, ta = p
                    own = torch.stack([k1, k2])[ty]; pe = torch.stack([c1, c2])[ty]
                    e = (th * lp_use if use[0] else 0*lp_use) + (sg * EPS if use[1] else 0*EPS) + (ta * RT[:, None] if use[2] else 0*RT[:, None])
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
                if nm == 'all_three': p_all.append(p.detach().numpy())
        c = cnt.numpy(); I = np.random.default_rng(0).integers(0, len(c), (5000, len(c)))
        tag = f'clean={int(clean_lone)} det_LP={int(use_det)}'
        mp = np.mean([np.r_[x[:5], abs(x[5]), x[6]] for x in p_all], 0).round(2).tolist()
        print(f'  Q3 4-fold ({tag}, {len(qs)} q, {n} ch) all3_p={mp}: ' + ' | '.join(f'{k}={-gains[k].sum()/c.sum():.4f}' for k in gains))
        for a, b in (('all_three', 'pop+right'), ('all_three', 'pull+right'), ('pop+right', 'no_field')):
            g = gains[a] - gains[b]; z = g[I].sum(1) / c[I].sum(1)
            print(f'     {a:10s} vs {b:10s}: {g.sum()/c.sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]')

run_field_q3(clean_lone=False)
run_field_q3(clean_lone=True)

print('\n=== 2. FIELD.PY QWEN4: PROVE LONE CONTAMINATION ON SPLIT155 (FRESH ONLY vs INCL H[0]) ===')
E = f'{ROOT}/experiments/'
def lb(x): return (x.get('parsed') or {}).get('label')
fresh4 = collections.defaultdict(collections.Counter)
for l in open(E + 'split155_20261230/judge.jsonl'):
    x = json.loads(l); k = x['key'].split('|')
    if k[0] == 'fresh' and lb(x): fresh4[k[1]][lb(x)] += 1
print(f'Qwen4 fresh questions: {len(fresh4)}, avg fresh samples/q: {np.mean([sum(c.values()) for c in fresh4.values()]):.1f}')

def run_field_q4_split155(include_h0=True, R=192):
    qs_keep = set(fresh4)
    lone = collections.defaultdict(collections.Counter)
    for q, c in fresh4.items(): lone[q].update(c)
    if include_h0:
        for w in A['first']:
            if w['q'] in qs_keep: lone[w['q']].update(w['l'])
    tr = []
    for w in A['deb']:
        if w['model'] == 'Qwen4' and w['plain'] and w['q'] in qs_keep and None not in w['H'][0]:
            for t in range(len(w['H']) - 1):
                x, y = w['H'][t], w['H'][t+1]
                if None in x or len(set(x)) == 1: continue
                for i in range(4):
                    if y[i] in x:
                        tr.append((w['q'], int(t > 0), x[i], [x[j] for j in range(4) if j != i], sorted(set(x)), y[i]))
    for w in A['firm']:
        if w['q'] not in qs_keep or len(set(w['l0'])) == 1: continue
        for i in range(4):
            if w['s'][i] in set(w['l0']):
                tr.append((w['q'], 2, w['l0'][i], [], sorted(set(w['l0'])), w['s'][i]))
    for l in open(E + 'split155_20261230/judge.jsonl'):
        x = json.loads(l); k = x['key'].split('|')
        if k[0] == 'duel' and k[1] in qs_keep and lb(x) in ('A', 'B'):
            tr.append((k[1], 3, None, [], [k[2], k[3]], k[2] if lb(x) == 'A' else k[3]))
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
    al = np.full((len(qs), KO), .05)
    for q in qs:
        for j, o in enumerate(opt[q]): al[qx[q], j] += lone[q][o]
    LP = torch.tensor(np.log(np.maximum(rng.gamma(np.repeat(al[:, None], R, 1)), 1e-12)), dtype=torch.float32)
    LP = LP - LP.mean(2, keepdim=True)
    EPS = torch.tensor(rng.normal(size=(len(qs), R, KO)), dtype=torch.float32)
    RT = torch.tensor([[float(j < len(opt[q]) and opt[q][j] == G[q]) for j in range(KO)] for q in qs])
    cnt = torch.bincount(qi, minlength=len(qs)).float()
    fold_id = np.array([int(hashlib.md5(q.encode()).hexdigest(), 16) % 4 for q in qs])
    gains = {nm: np.zeros(len(qs)) for nm in ('no_field', 'pop+right', 'pull+right', 'all_three')}
    for fd in range(4):
        tst = torch.tensor(fold_id == fd); w_tr = (~tst).float()
        for nm, use in (('no_field', (0,0,0)), ('pop+right', (1,0,1)), ('pull+right', (0,1,1)), ('all_three', (1,1,1))):
            p = torch.tensor([1.5, 1.3, 1., 1., 1.5, 1., .3, .8, .5], requires_grad=True)
            o = torch.optim.LBFGS([p], max_iter=30, line_search_fn='strong_wolfe', tolerance_change=1e-6)
            def ll_fn(p):
                k1, c1, k2, c2, ks, sd, th, sg, ta = p
                own = torch.stack([k1, k2, ks, 0*k1])[ty]; pe = torch.stack([c1, c2, 0*c1, 0*c1])[ty]
                sc = torch.where(ty == 3, sd, torch.ones(()))
                e = (th * LP if use[0] else 0*LP) + (sg * EPS if use[1] else 0*EPS) + (ta * RT[:, None] if use[2] else 0*RT[:, None])
                u = (own[:, None]*F[...,0] + pe[:, None]*F[...,1])[:, None] + sc[:, None, None]*e[qi]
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
    print(f'  Q4 split155 4-fold (incl_H0={int(include_h0)}, {len(qs)} q, {n} ch): ' + ' | '.join(f'{k}={-gains[k].sum()/c.sum():.4f}' for k in gains))
    for a, b in (('all_three', 'pop+right'), ('all_three', 'pull+right'), ('pop+right', 'no_field')):
        g = gains[a] - gains[b]; z = g[I].sum(1) / c[I].sum(1)
        print(f'     {a:10s} vs {b:10s}: {g.sum()/c.sum():+.4f} [{np.percentile(z,2.5):+.4f}, {np.percentile(z,97.5):+.4f}]')

run_field_q4_split155(include_h0=True)
run_field_q4_split155(include_h0=False)
