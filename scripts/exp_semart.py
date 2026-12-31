"""Beyond style, on an independent collection: SemArt (Web Gallery of Art) school and period classification,
artist-disjoint 20/80 val/test resplits (5 seeds, the same greedy artist-grouped splitter as the style datasets).
usage: exp_semart.py <task> <tag> -> results/exp_semart/<task>_<tag>.csv"""
import sys, os, json, time; sys.path.insert(0, 'src'); sys.path.insert(0, './external/hyper2_analysis')
import numpy as np, pandas as pd
from artist_split import artist_disjoint_split
import zoo, textbank
from lab import SEEDS, SHORT
task, tag = sys.argv[1], sys.argv[2]; OUTD = sys.argv[4] if len(sys.argv) > 4 else 'results/exp_semart'; os.makedirs('results/exp_semart/splits', exist_ok=True); os.makedirs(OUTD, exist_ok=True)
methods = sys.argv[3].split(',') if len(sys.argv) > 3 else ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'Ours (inductive)', 'kNN-SP', 'ZLaP',
                                                            'DCLIP+ZLaP', 'CuPL+ZLaP', 'TransCLIP', 'Ours', 'Ours-KB+TransCLIP']
d = pd.read_csv('data_semart/semart_tasks.csv'); lab = d[task].values; keep = lab >= 0
X = np.load(f'cache/semart_{tag}.npz')['X'][keep]; y = lab[keep]; A = d.author.str.lower().str.strip().values[keep]
B = textbank.load(f'semart-{task}', tag); Y = zoo.softmax(float(B['scale']) * X @ B['clf'].T); rows = []
import entities   # 'Ours (strict KB)': every SemArt author removed from the KB at entity level (+ lexical rules with ENTITY_LEXICAL=1)
STRICT = ~entities.kb_entity_hits(B['pkeys'], B['pvariants'], sorted(set(A)))
for s in SEEDS:
    f = f'results/exp_semart/splits/{task}_seed{s}.npz'
    if not os.path.exists(f):
        v, t = artist_disjoint_split(y, A, s); np.savez(f, val=v, test=t)
    z = np.load(f); v, t = z['val'], z['test']; assert not set(A[v]) & set(A[t])
    cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for m in methods:
        for metric in ('bacc', 'top1'):
            t0 = time.time()
            if m == 'Ours (strict KB)': cfg, b, t1 = zoo.run('Ours', cV, y[v], cT, y[t], metric, mask=STRICT)
            else: cfg, b, t1 = zoo.run(m, cV, y[v], cT, y[t], metric)
            rows.append(dict(task=task, backbone=SHORT.get(tag, tag), seed=s, method=m, selected_by=metric, bacc=b, top1=t1, n_val=len(v), n_test=len(t), cfg=json.dumps(cfg, default=str)))
            print(f'{task} {SHORT.get(tag, tag)} {s} {m:18s} {metric} bAcc={100*b:.2f} top1={100*t1:.2f} ({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(f'{OUTD}/{task}_{tag}.csv', index=False)
