"""5 seeds x 2 datasets x 4 backbones, artist-disjoint; per-seed val selection; writes results/<name>.csv."""
import sys, os, json, argparse; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
from lab import *; from pipeline import Runner, GRID
from methods import bacc_t
ap = argparse.ArgumentParser(); ap.add_argument('--kb', default='kb'); ap.add_argument('--draws', default='d0'); ap.add_argument('--name', default='main_d0'); ap.add_argument('--tta', action='store_true'); ap.add_argument('--v2', action='store_true')
a = ap.parse_args(); rows = []
import pipeline
if a.v2: pipeline.GRID.clear(); pipeline.GRID.update(pipeline.GRID_V2)
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/{a.kb}_{ds}_{a.draws}_{tg}.npz')
        X, Yv = P.X, P.Y
        if a.tta: tt = np.load(f'cache/tta_{ds}_{tg}.npz'); X, Yv = tt['X'], tt['Y']
        R = Runner(X, Yv, kb['E'], kb['M']); y = P.labels
        for s in SEEDS:
            v, t = P.splits[s]
            for mi, mname in ((0, 'bacc'), (1, 'top1')):
                cfg = R.select(y, v, mi)
                S = R.scores(*cfg); p = S.argmax(1)[t.tolist()]
                b, t1 = bacc_t(y[t], p, P.C)
                rows.append(dict(dataset=ds, backbone=SHORT[tg], seed=s, selected_by=mname, bacc=b, top1=t1, cfg=json.dumps(cfg)))
            print(ds, SHORT[tg], s, rows[-2]['cfg'], '%.2f' % (100 * rows[-2]['bacc']), flush=True)
pd.DataFrame(rows).to_csv(f'results/{a.name}.csv', index=False)
