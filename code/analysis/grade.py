"""Grade Title 5 traces with math-verify. Writes one row per (model, question) and prints compact summaries.
Probe at budget k: forced answer after k thinking tokens of sample 0; where sample 0 had already finished
thinking before k, the budget-k answer is sample 0's own final answer."""
import glob, json, os, sys
import numpy as np, pandas as pd
from math_verify import parse, verify
IN, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
CKPT = [256, 512, 768, 1024, 1536, 2048, 3072]

cache = {}
def ok(pred, gold):
    if pred is None or str(pred).strip() == '': return 0
    key = (str(pred), str(gold))
    if key in cache: return cache[key]
    try:
        g = parse('\\boxed{' + str(gold) + '}'); p = parse('\\boxed{' + str(pred) + '}')
        v = int(bool(g) and bool(p) and verify(g, p))
    except Exception:
        v = 0
    cache[key] = v; return v

rows = []
for f in sorted(glob.glob(IN + '/**/traces/*.jsonl', recursive=True)):
    for line in open(f):
        r = json.loads(line)
        row = dict(model=r['model'], bench=r['bench'], qid=r['qid'], prompt_tokens=r['prompt_tokens'])
        for i, s in enumerate(r['samples']):
            row[f's{i}_ok'] = ok(s['pred'], r['gold']); row[f's{i}_tok'] = s['n_tokens']
            row[f's{i}_think'] = s['think_tokens']; row[f's{i}_trunc'] = int(s['finish'] == 'length')
        t0 = r['samples'][0]['think_tokens']
        for k in CKPT:
            if str(k) in r['probes']:
                row[f'p{k}'] = ok(r['probes'][str(k)], r['gold'])
                row[f'p{k}_same'] = int(str(r['probes'][str(k)]).strip() == str(r['samples'][0]['pred']).strip())
            else:
                row[f'p{k}'] = row['s0_ok']; row[f'p{k}_same'] = 1
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv(OUT + '/graded_per_question.csv', index=False)
ns = len([c for c in df.columns if c.endswith('_ok')])
df['acc'] = df[[f's{i}_ok' for i in range(ns)]].mean(1)
df['tok'] = df[[f's{i}_tok' for i in range(ns)]].mean(1)
df['trunc'] = df[[f's{i}_trunc' for i in range(ns)]].mean(1)
print('N', df.groupby(['model', 'bench']).size().to_dict())
for (m, b), g in df.groupby(['model', 'bench']):
    curve = ' '.join(f"{k}:{g[f'p{k}'].mean():.3f}" for k in CKPT)
    print(f"S {m},{b},n={len(g)},acc={g.acc.mean():.3f},s0={g.s0_ok.mean():.3f},tok={g.tok.mean():.0f},trunc={g.trunc.mean():.3f},probe[{curve}]")
    # earliest budget at which the forced answer is right and stays right through all later checkpoints and the final
    pc = g[[f'p{k}' for k in CKPT]].values
    stable = [next((CKPT[j] for j in range(len(CKPT)) if pc[i, j:].all() and g.s0_ok.values[i]), None) for i in range(len(g))]
    st = pd.Series(stable)
    print(f"E {m},{b},solved_final={g.s0_ok.mean():.3f},stable_by_256={(st==256).mean():.3f},by_1024={st.le(1024).mean():.3f},by_3072={st.notna().mean():.3f}")
print('VERIFY_CACHE', len(cache))
