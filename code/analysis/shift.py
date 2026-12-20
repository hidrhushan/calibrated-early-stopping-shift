"""Title 5, shift study: can calibrated early stopping be repaired under easy-to-hard shift?
Same per-question construction as sched.py (forced answers at checkpoints, loss = disagreement with the
max-budget answer). For each model and each of 200 random splits we compare, at eps in {0.05, 0.10}, delta 0.1:
  pooled   - LTT calibrated on half of GSM8K+MATH500 (as in sched.py)
  mixture  - LTT calibrated on that half plus a labelled half of the hard pool (stratified by benchmark)
  hardonly - LTT calibrated on the labelled half of the hard pool alone
  weighted - LTT on the easy half with importance weights from a logistic classifier (easy vs unlabelled hard
             half) on runtime features observable by 512 tokens; weighted risk with an effective-sample-size
             binomial test (approximate: weights are estimated and clipped at 20)
Each rule is evaluated on the held-out easy half and on the held-out half of every hard benchmark.
Violation = held-out disagreement > eps. Violation rates come with Wilson 95% intervals over splits."""
import glob, json, os, sys, random
import numpy as np, pandas as pd
from math_verify import parse, verify
from scipy.stats import binom, norm
from sklearn.linear_model import LogisticRegression
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
NSPLIT = int(sys.argv[3]) if len(sys.argv) > 3 else 200
CK = [256, 512, 768, 1024, 1536, 2048, 3072]
EASY = ('gsm8k', 'math500')
_c = {}
def same(a, b):
    if a is None or b is None or str(a).strip() == '' or str(b).strip() == '': return False
    a, b = str(a).strip(), str(b).strip()
    if a == b: return True
    k = (a, b)
    if k not in _c:
        try: _c[k] = bool(verify(parse('\\boxed{' + b + '}'), parse('\\boxed{' + a + '}')))
        except Exception: _c[k] = False
    return _c[k]

Q = []
for f in sorted(glob.glob(IN + '/**/traces/*.jsonl', recursive=True)):
    for line in open(f):
        r = json.loads(line); s0 = r['samples'][0]
        trunc = s0['finish'] == 'length'; nt = s0['n_tokens']
        ans, cost = [], []
        for k in CK:
            if str(k) in r['probes']: ans.append(r['probes'][str(k)]); cost.append(k)
            else:
                ans.append(s0['pred'] if not trunc else r['probes'].get('3072')); cost.append(min(k, nt) if not trunc else k)
        A_end = s0['pred'] if not trunc else ans[-1]
        Q.append(dict(model=r['model'], bench=r['bench'], gold=r['gold'], ans=ans, cost=cost, plen=r['prompt_tokens'],
                      A_end=A_end, end_cost=nt))
print('Q', len(Q))
for q in Q:
    q['ok'] = [int(same(a, q['gold'])) for a in q['ans']]; q['ok_end'] = int(same(q['A_end'], q['gold']))
    q['agree'] = [int(same(a, q['A_end'])) for a in q['ans']]
    st = [0]
    for j in range(1, len(CK)): st.append(st[-1] + 1 if same(q['ans'][j], q['ans'][j - 1]) else 0)
    q['stab'] = st
    q['ended'] = [int(c < k) for c, k in zip(q['cost'], CK)]

CONFIGS = [(r, m) for r in (3, 2, 1) for m in CK]
def stop_rule(q, r, m):
    for j, k in enumerate(CK):
        if q['ended'][j]: return j
        if k >= m and q['stab'][j] >= r: return j
    return None

def tables(qs):
    """per config x question: disagreement, tokens, correctness of the stopped answer"""
    D = np.zeros((len(CONFIGS), len(qs))); T = np.zeros_like(D); A = np.zeros_like(D)
    for i, c in enumerate(CONFIGS):
        for n, q in enumerate(qs):
            j = stop_rule(q, *c)
            if j is None: T[i, n] = q['end_cost']; A[i, n] = q['ok_end']
            else: D[i, n] = 1 - q['agree'][j]; T[i, n] = q['cost'][j]; A[i, n] = q['ok'][j]
    return D, T, A

def features(qs):
    return np.array([[q['stab'][1], q['ended'][0], q['ended'][1], int(same(q['ans'][0], q['ans'][1])), np.log(q['plen'])] for q in qs], float)

def ltt(D, T, idx, eps, delta=0.1, w=None):
    """fixed-sequence LTT over configs ordered by calibration tokens (most conservative first);
    with weights w, the risk is the weighted mean and n the effective sample size"""
    if len(idx) == 0: return None
    if w is None: w = np.ones(len(idx))
    sw = w.sum(); neff = sw ** 2 / (w ** 2).sum()
    order = np.argsort(-(T[:, idx] @ w) / sw); chosen = None
    for i in order:
        r = (D[i, idx] @ w) / sw
        p = binom.cdf(np.floor(r * neff), max(int(np.floor(neff)), 1), eps)
        if p <= delta: chosen = i
        else: break
    return chosen

def wilson(k, n):
    if n == 0: return (np.nan, np.nan)
    z = norm.ppf(0.975); p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)

summary = []
for model in sorted({q['model'] for q in Q}):
    QM = [q for q in Q if q['model'] == model]
    D, T, A = tables(QM); X = features(QM)
    bench = np.array([q['bench'] for q in QM]); full_tok = np.array([q['end_cost'] for q in QM], float)
    easy = np.where(np.isin(bench, EASY))[0]
    hards = sorted(set(bench) - set(EASY))
    rows = []
    for split in range(NSPLIT):
        rng = np.random.default_rng(split)
        e = rng.permutation(easy); ecal, ete = e[:len(e) // 2], e[len(e) // 2:]
        hcal, hte = [], {}
        for b in hards:
            h = rng.permutation(np.where(bench == b)[0]); hcal += list(h[:len(h) // 2]); hte[b] = h[len(h) // 2:]
        hcal = np.array(hcal, int)
        Xc = np.vstack([X[ecal], X[hcal]]); yc = np.r_[np.zeros(len(ecal)), np.ones(len(hcal))]
        clf = LogisticRegression(max_iter=1000).fit(Xc, yc)
        p = clf.predict_proba(X[ecal])[:, 1]
        w = np.clip(p / (1 - p) * len(ecal) / len(hcal), 0, 20); w = w / w.mean()
        for eps in (0.05, 0.10):
            rules = dict(pooled=ltt(D, T, ecal, eps), mixture=ltt(D, T, np.r_[ecal, hcal], eps),
                         hardonly=ltt(D, T, hcal, eps), weighted=ltt(D, T, ecal, eps, w=w))
            for meth, i in rules.items():
                tests = dict(easy=ete, **hte)
                for b, idx in tests.items():
                    if i is None:  # no config certified: run every question to the end
                        dis, tok, acc = 0.0, full_tok[idx].mean(), np.mean([QM[n]['ok_end'] for n in idx])
                    else:
                        dis, tok, acc = D[i, idx].mean(), T[i, idx].mean(), A[i, idx].mean()
                    rows.append(dict(model=model, split=split, eps=eps, method=meth, test=b, cfg=None if i is None else str(CONFIGS[i]),
                                     dis=dis, tok=tok, acc=acc, full_tok=full_tok[idx].mean(), n=len(idx)))
    R = pd.DataFrame(rows); R.to_csv(f'{OUT}/shift_{model}.csv', index=False)
    for (eps, meth, b), g in R.groupby(['eps', 'method', 'test'], sort=False):
        k = int((g.dis > eps).sum()); lo, hi = wilson(k, len(g))
        none = g.cfg.isna().mean()
        line = (f"SHIFT {model},eps={eps},{meth},{b},n={int(g.n.iloc[0])},dis={g.dis.mean():.3f},viol={k / len(g):.3f}"
                f",ci=[{lo:.3f},{hi:.3f}],tok={g.tok.mean():.0f},full={g.full_tok.mean():.0f},save={1 - g.tok.mean() / g.full_tok.mean():.3f}"
                f",acc={g.acc.mean():.3f},none={none:.2f}")
        print(line); summary.append(line)
open(f'{OUT}/shift_summary.txt', 'w').write('\n'.join(summary) + '\n')
