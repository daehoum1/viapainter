"""Larger backbones: Vanilla / refinement-only (no KB) / KB only / full, 5 artist-disjoint seeds, bAcc-selected."""
import sys, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import pipeline; from lab import *; from pipeline import Runner; from methods import bacc_t
FULL = dict(pipeline.GRID)
VAR = {'Vanilla': (dict(FULL, lam=(0.0,), alpha=(0.0,), sk=(0,)), (0,)), 'Refine only (no KB)': (dict(FULL, lam=(0.0,)), (0, 200, 400)),
       'KB only': (dict(FULL, alpha=(0.0,), sk=(0,)), (0,)), 'Full': (FULL, (0, 200, 400))}
tag = sys.argv[1]; rows = []
for ds in DATASETS:
    P = Pool(ds, TAGS[0]); z = np.load(f'cache/large_{ds}_{tag}.npz'); y = P.labels; R = Runner(z['X'], z['Y'], z['E'], z['M'])
    for s in SEEDS:
        v, t = P.splits[s]
        for name, (g, pr) in VAR.items():
            pipeline.GRID.clear(); pipeline.GRID.update(g); pipeline.PROBE = pr
            cfg = R.select(y, v, 0); b, t1 = bacc_t(y[t], R.scores(*cfg).argmax(1)[t.tolist()], P.C)
            rows.append(dict(dataset=ds, backbone=tag, seed=s, variant=name, bacc=b, top1=t1, cfg=json.dumps(cfg)))
d = pd.DataFrame(rows); d.to_csv(f'results/large_{tag}.csv', index=False)
print((d.groupby(['dataset', 'variant']).bacc.agg(['mean', 'std']) * 100).round(2).unstack().to_string())
