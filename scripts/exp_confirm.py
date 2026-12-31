"""Confirmatory protocol (round-2 review, R2 2.5): tuning AND testing inside the never-inspected original training
partitions. For each dataset the held-out images are re-split 20/80 into artist-disjoint validation/test partitions (5 seeds,
same greedy splitter as the pool); every method is selected on the held-out validation part and run on the held-out test part
alone. No image of either part was looked at during development. WikiArt: 47,559 images / 368 painters (none in the pool).
MP100k: all 46,935 training images (their painters also occur in the pool, their images do not).
Also 'Ours (strict KB)': every painter of the dataset (pool or held-out) removed from the KB at entity level.
usage: exp_confirm.py <ds> <tag> [methods] -> results/exp_confirm/<ds>_<tag>.csv"""
import sys, os, json, time; sys.path.insert(0, 'src'); sys.path.insert(0, './external/hyper2_analysis')
import numpy as np, pandas as pd
from artist_split import artist_disjoint_split
import data, textbank, zoo, entities
from lab import SEEDS, SHORT
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_confirm/splits', exist_ok=True)
methods = sys.argv[3].split(',') if len(sys.argv) > 3 else list(zoo.METHODS) + ['Ours (strict KB)']
OUT = sys.argv[4] if len(sys.argv) > 4 else 'results/exp_confirm'; os.makedirs(OUT, exist_ok=True)
_, _, _, _, ap_ = data.pool(ds, tag); X, Y, y, A, _ = data.heldout(ds, tag); B = textbank.load(ds, tag)
strict = ~entities.kb_entity_hits(B['pkeys'], B['pvariants'], set(A) | set(ap_))
rows = []
for s in SEEDS:
    f = f'results/exp_confirm/splits/{ds}_seed{s}.npz'
    if not os.path.exists(f): v, t = artist_disjoint_split(y, A, s); np.savez(f, val=v, test=t)
    z = np.load(f); v, t = z['val'], z['test']; assert not set(A[v]) & set(A[t])
    cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for m in methods:
        for metric in ('bacc', 'top1'):
            t0 = time.time()
            if m == 'Ours (strict KB)': cfg, b, t1 = zoo.run('Ours', cV, y[v], cT, y[t], metric, mask=strict)
            else: cfg, b, t1 = zoo.run(m, cV, y[v], cT, y[t], metric)
            rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, method=m, selected_by=metric, bacc=b, top1=t1,
                             n_val=len(v), n_test=len(t), kb_strict=int(strict.sum()), cfg=json.dumps(cfg, default=str)))
            print(f'{ds} {SHORT.get(tag, tag)} {s} {m:22s} {metric} bAcc={100*b:.2f} top1={100*t1:.2f} ({time.time()-t0:.0f}s)', flush=True)
        pd.DataFrame(rows).to_csv(f'{OUT}/{ds}_{tag}.csv', index=False)
