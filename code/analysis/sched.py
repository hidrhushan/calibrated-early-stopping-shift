"""Title 5: budget scheduling and calibrated early stopping, simulated offline from saved traces.
Per question: forced answers a_k at checkpoints CKPT (greedy probe after k thinking tokens of sample 0;
once sample 0 has finished thinking, its own final answer). Max-budget answer A_end = sample 0's final
answer, or a_3072 when sample 0 was truncated at 4096 tokens (it never wrote an answer).
Cost of stopping at checkpoint k = min(k, n_tokens of sample 0); running to the end costs n_tokens."""
import glob, json, os, sys, random
import numpy as np, pandas as pd
from math_verify import parse, verify
from scipy.stats import binom
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
CK = [256, 512, 768, 1024, 1536, 2048, 3072]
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
                a_end_nat = s0['pred'] if not trunc else (r['probes'].get('3072'))
                ans.append(a_end_nat); cost.append(min(k, nt) if not trunc else k)
        A_end = s0['pred'] if not trunc else ans[-1]
        Q.append(dict(model=r['model'], bench=r['bench'], qid=r['qid'], gold=r['gold'], ans=ans, cost=cost, plen=r['prompt_tokens'],
                      A_end=A_end, end_cost=nt, think=s0['think_tokens'], trunc=trunc))
print('Q', len(Q))
for q in Q:
    q['ok'] = [int(same(a, q['gold'])) for a in q['ans']]; q['ok_end'] = int(same(q['A_end'], q['gold']))
    q['agree'] = [int(same(a, q['A_end'])) for a in q['ans']]
    # stability: number of consecutive checkpoints (ending at j) whose answers agree with the previous one
    st = [0]
    for j in range(1, len(CK)):
        st.append(st[-1] + 1 if same(q['ans'][j], q['ans'][j - 1]) else 0)
    q['stab'] = st
    q['ended'] = [int(c < k) for c, k in zip(q['cost'], CK)]  # sample finished thinking before k

def stop_rule(q, r, m):
    """first checkpoint j with CK[j] >= m and (stability >= r or thinking already ended); else run to end"""
    for j, k in enumerate(CK):
        if q['ended'][j]: return j
        if k >= m and q['stab'][j] >= r: return j
    return None

def evaluate(qs, r, m):
    acc = tok = dis = 0
    for q in qs:
        j = stop_rule(q, r, m)
        if j is None: acc += q['ok_end']; tok += q['end_cost']
        else: acc += q['ok'][j]; tok += q['cost'][j]; dis += 1 - q['agree'][j]
    n = len(qs); return acc / n, tok / n, dis / n

CONFIGS = [(r, m) for r in (3, 2, 1) for m in CK]
def ltt(cal, eps, delta=0.1):
    """fixed-sequence test from the most conservative config to the most aggressive (by calibration tokens);
    returns the last config whose binomial p-value for H0: disagreement > eps stays below delta."""
    order = sorted(CONFIGS, key=lambda c: -evaluate(cal, *c)[1]); chosen = None; n = len(cal)
    for c in order:
        d = evaluate(cal, *c)[2]; k = round(d * n)
        p = binom.cdf(k, n, eps)
        if p <= delta: chosen = c
        else: break
    return chosen


def bin_of(q, cuts):
    """runtime difficulty bin: did the forced answer already agree between 256 and 512 tokens (or thinking ended),
    crossed with prompt-length tercile (cut points from calibration data)."""
    early = int(q['ended'][1] or q['stab'][1] >= 1)
    t = int(q['plen'] > cuts[0]) + int(q['plen'] > cuts[1])
    return early * 3 + t

def evaluate_bins(qs, cfg_by_bin, cuts):
    acc = tok = dis = 0
    for q in qs:
        c = cfg_by_bin.get(bin_of(q, cuts))
        j = stop_rule(q, *c) if c is not None else None
        if j is None: acc += q['ok_end']; tok += q['end_cost']
        else: acc += q['ok'][j]; tok += q['cost'][j]; dis += 1 - q['agree'][j]
    n = len(qs); return acc / n, tok / n, dis / n

df = pd.DataFrame([{k: v for k, v in q.items() if k in ('model', 'bench', 'ok_end', 'end_cost', 'trunc')} for q in Q])
for (m_, b), g in df.groupby(['model', 'bench']):
    print(f"BASE {m_},{b},n={len(g)},acc_end={g.ok_end.mean():.3f},tok_end={g.end_cost.mean():.0f},trunc={g.trunc.mean():.3f}")

rows = []
for model in sorted({q['model'] for q in Q}):
    QM = [q for q in Q if q['model'] == model]
    by = {}
    for q in QM: by.setdefault(q['bench'], []).append(q)
    # fixed caps and stability rules, per bench
    for b, qs in by.items():
        for j, k in enumerate(CK):
            acc = np.mean([q['ok'][j] for q in qs]); tok = np.mean([q['cost'][j] for q in qs])
            rows.append(dict(model=model, bench=b, policy=f'cap{k}', acc=acc, tok=tok))
        for r in (1, 2):
            a, t, d = evaluate(qs, r, 256); rows.append(dict(model=model, bench=b, policy=f'stable_r{r}', acc=a, tok=t, dis=d))
        orc = np.mean([max(q['ok'] + [q['ok_end']]) for q in qs])
        otok = np.mean([next((q['cost'][j] for j in range(len(CK)) if q['ok'][j]), q['end_cost']) for q in qs])
        rows.append(dict(model=model, bench=b, policy='oracle', acc=orc, tok=otok))
        rows.append(dict(model=model, bench=b, policy='full', acc=np.mean([q['ok_end'] for q in qs]), tok=np.mean([q['end_cost'] for q in qs])))
    # shared budget B = per * n: every question starts at the first checkpoint; then, round after round, the budget
    # goes to questions that have not finished thinking, least stable answer first, one checkpoint at a time,
    # until no question can be advanced within the budget. Compared with a fixed per-question cap of equal spend.
    for b, qs in by.items():
        for per in (512, 768, 1024, 1536, 2048):
            B = per * len(qs); pos = {id(q): 0 for q in qs}; spent = sum(q['cost'][0] for q in qs)
            moved = True
            while moved:
                moved = False
                cand = [q for q in qs if pos[id(q)] < len(CK) - 1 and not q['ended'][pos[id(q)]]]
                for q in sorted(cand, key=lambda q: (q['stab'][pos[id(q)]], q['cost'][pos[id(q)] + 1] - q['cost'][pos[id(q)]])):
                    j = pos[id(q)]; step = q['cost'][j + 1] - q['cost'][j]
                    if spent + step > B: continue
                    spent += step; pos[id(q)] = j + 1; moved = True
            acc = np.mean([q['ok'][pos[id(q)]] for q in qs])
            # fixed cap with the same mean spend: the largest checkpoint whose mean cost fits
            caps = [(j, np.mean([q['cost'][j] for q in qs])) for j in range(len(CK))]
            jcap = max([j for j, c in caps if c <= per] or [0])
            accf = np.mean([q['ok'][jcap] for q in qs]); tokf = caps[jcap][1]
            rows.append(dict(model=model, bench=b, policy=f'shared{per}', acc=acc, tok=spent / len(qs)))
            rows.append(dict(model=model, bench=b, policy=f'fixedmatch{per}', acc=accf, tok=tokf))
    # calibrated stop under shift: calibrate on half of gsm8k+math500, test in-distribution and on hard sets
    easy = [q for q in QM if q['bench'] in ('gsm8k', 'math500')]
    hard = {b: qs for b, qs in by.items() if b not in ('gsm8k', 'math500')}
    for eps in (0.05, 0.1):
        res = []
        for split in range(50):
            rng = random.Random(split); e = easy[:]; rng.shuffle(e)
            cal, te = e[:len(e) // 2], e[len(e) // 2:]
            c = ltt(cal, eps)
            cuts = np.quantile([q['plen'] for q in cal], [1 / 3, 2 / 3])
            mcfg = {}
            for bb in range(6):
                cb = [q for q in cal if bin_of(q, cuts) == bb]
                mcfg[bb] = ltt(cb, eps) if len(cb) >= 30 else None
            out = dict(split=split, cfg=c)
            if c is not None:
                a, t, d = evaluate(te, *c); out.update(id_acc=a, id_tok=t, id_dis=d)
                for b, qs in hard.items():
                    a, t, d = evaluate(qs, *c); out.update({f'{b}_acc': a, f'{b}_tok': t, f'{b}_dis': d})
            a, t, d = evaluate_bins(te, mcfg, cuts); out.update(mid_acc=a, mid_tok=t, mid_dis=d)
            for b, qs in hard.items():
                a, t, d = evaluate_bins(qs, mcfg, cuts); out.update({f'm{b}_acc': a, f'm{b}_tok': t, f'm{b}_dis': d})
            res.append(out)
        R = pd.DataFrame(res); R.to_csv(f'{OUT}/ltt_{model}_eps{eps}.csv', index=False)
        ok = R[R.cfg.notna()]
        line = f"LTT {model},eps={eps},chosen={len(ok)}/50,cfgs={ok.cfg.astype(str).value_counts().to_dict()},id_dis={ok.id_dis.mean():.3f},id_viol={(ok.id_dis > eps).mean():.2f},id_tok={ok.id_tok.mean():.0f},id_acc={ok.id_acc.mean():.3f}"
        for b in hard:
            line += f",{b}_dis={ok[f'{b}_dis'].mean():.3f},{b}_viol={(ok[f'{b}_dis'] > eps).mean():.2f},{b}_tok={ok[f'{b}_tok'].mean():.0f},{b}_acc={ok[f'{b}_acc'].mean():.3f}"
        print(line)
        line = f"MOND {model},eps={eps},id_dis={R.mid_dis.mean():.3f},id_viol={(R.mid_dis > eps).mean():.2f},id_tok={R.mid_tok.mean():.0f},id_acc={R.mid_acc.mean():.3f}"
        for b in hard:
            line += f",{b}_dis={R[f'm{b}_dis'].mean():.3f},{b}_viol={(R[f'm{b}_dis'] > eps).mean():.2f},{b}_tok={R[f'm{b}_tok'].mean():.0f},{b}_acc={R[f'm{b}_acc'].mean():.3f}"
        print(line)
        # share of questions per bin, calibration vs each hard benchmark
        cuts = np.quantile([q['plen'] for q in easy], [1 / 3, 2 / 3])
        print('BINS', model, 'easy', np.bincount([bin_of(q, cuts) for q in easy], minlength=6).round(0).tolist(),
              {b: np.bincount([bin_of(q, cuts) for q in qs], minlength=6).tolist() for b, qs in hard.items()})
        # conditional disagreement of the pooled rule per bin, easy vs hard (is the shift a covariate shift?)
        c0 = ltt(easy, eps)
        if c0 is not None:
            for bb in range(6):
                e = [q for q in easy if bin_of(q, cuts) == bb]; h = [q for b, qs in hard.items() for q in qs if bin_of(q, cuts) == bb]
                if e and h: print(f"COND {model},eps={eps},bin={bb},easy_n={len(e)},easy_dis={evaluate(e, *c0)[2]:.3f},hard_n={len(h)},hard_dis={evaluate(h, *c0)[2]:.3f}")
T = pd.DataFrame(rows); T.to_csv(OUT + '/sched_policies.csv', index=False)
for _, r in T.iterrows():
    print(f"P {r.model},{r.bench},{r.policy},{r.acc:.3f},{r.tok:.0f}" + (f",{r.dis:.3f}" if 'dis' in r and pd.notna(r.get('dis')) else ''))
