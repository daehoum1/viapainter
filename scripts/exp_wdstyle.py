"""WD-Style (independent labels and images): every method, creator-disjoint 20/80 val/test resplits (5 seeds, same greedy
splitter), plus ViaPainter with every WD-Style creator removed from the KB at entity (QID) level.
usage: exp_wdstyle.py <tag> [methods] -> results/exp_wdstyle/<tag>.csv"""
import sys, os, json, time; sys.path.insert(0, 'src'); sys.path.insert(0, './external/hyper2_analysis')
import numpy as np, pandas as pd
from artist_split import artist_disjoint_split
import zoo, textbank, entities
from lab import SEEDS, SHORT
tag = sys.argv[1]; os.makedirs('results/exp_wdstyle/splits', exist_ok=True)
methods = (sys.argv[2].split(';') if ';' in sys.argv[2] else sys.argv[2].split(',')) if len(sys.argv) > 2 else ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'CHiLS', 'Ours (inductive)', 'kNN-SP', 'ZLaP',
                                                            'DCLIP+ZLaP', 'CuPL+ZLaP', 'CGPR', 'TransCLIP', 'StatA', 'Ours', 'Ours-KB+TransCLIP', 'Ours-KB+StatA']
d = pd.read_csv('data_wdstyle/meta.csv'); cls = textbank.WD_STYLES; y = d['style'].map({c: i for i, c in enumerate(cls)}).values; A = d.creator.values
X = np.load(f'cache/wdstyle_img_{tag}.npz')['X']; B = textbank.load('wdstyle', tag); Y = zoo.softmax(float(B['scale']) * X @ B['clf'].T)
strict = ~np.isin(B['pkeys'], list(set(A)))   # creators are Wikidata QIDs; KB keys are QIDs where resolved
strict &= ~entities.kb_entity_hits(B['pkeys'], B['pvariants'], list(d.creator_label.str.lower()))
OUT = sys.argv[3] if len(sys.argv) > 3 else 'results/exp_wdstyle'; os.makedirs(OUT, exist_ok=True)
rows = []
for s in SEEDS:
    f = f'results/exp_wdstyle/splits/seed{s}.npz'
    if not os.path.exists(f): v, t = artist_disjoint_split(y, A, s); np.savez(f, val=v, test=t)
    z = np.load(f); v, t = z['val'], z['test']; assert not set(A[v]) & set(A[t])
    cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for m in methods + ([] if len(sys.argv) > 3 else ['Ours (strict KB)', 'Ours (inductive, strict KB)']):
        for metric in ('bacc', 'top1'):
            t0 = time.time()
            if m == 'Ours (strict KB)': cfg, b, t1 = zoo.run('Ours', cV, y[v], cT, y[t], metric, mask=strict)
            elif m == 'Ours (inductive, strict KB)': cfg, b, t1 = zoo.run('Ours (inductive)', cV, y[v], cT, y[t], metric, mask=strict)
            else: cfg, b, t1 = zoo.run(m, cV, y[v], cT, y[t], metric)
            rows.append(dict(dataset='wdstyle', backbone=SHORT.get(tag, tag), seed=s, method=m, selected_by=metric, bacc=b, top1=t1,
                             n_val=len(v), n_test=len(t), kb=int(len(strict)), kb_strict=int(strict.sum()), cfg=json.dumps(cfg, default=str)))
            print(f'wdstyle {SHORT.get(tag, tag)} {s} {m:28s} {metric} bAcc={100*b:.2f} top1={100*t1:.2f} ({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/{tag}.csv', index=False)
