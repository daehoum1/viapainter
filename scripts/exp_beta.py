"""Reviewer 1, comment 4: sensitivity to the mixing weight of the painter-to-style map,
pi_beta = beta * norm(membership counts) + (1 - beta) * LLM distribution, beta in {0, .25, .5, .75, 1} (0.5 = default),
entity-level KB; inductive and full pipeline, 5 artist-disjoint seeds. -> results/exp_beta/<ds>_<tag>.csv"""
import sys, os, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_beta', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag)
Mc = B['pMc'] / B['pMc'].sum(1, keepdims=True); Md = B['pMd'] / B['pMd'].sum(1, keepdims=True); rows = []
for s in SEEDS:
    v, t = splits[s]; cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
        M = (beta * Mc + (1 - beta) * Md).astype(np.float32)
        for mode in ('ind', 'full'):
            g = None if mode == 'full' else dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=g, probe=zoo.PROBES if mode == 'full' else (0,), EM=(B['pE'], M), key=f'beta{beta}')
            rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, beta=beta, mode=mode, bacc=b, top1=t1, cfg=json.dumps(cfg)))
    print(ds, SHORT[tag], s, flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_beta/{ds}_{tag}.csv', index=False)
