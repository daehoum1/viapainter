"""Component ablation (bAcc-selected, 5 seeds): restricted grids of the same pipeline."""
import sys, json, argparse; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import pipeline; from lab import *; from pipeline import Runner; from methods import bacc_t
FULL = dict(pipeline.GRID); P0 = pipeline.PROBE
VAR = {
  'Vanilla':             (dict(FULL, lam=(0.0,), alpha=(0.0,), sk=(0,)), (0,)),
  'Refine only (no KB)': (dict(FULL, lam=(0.0,)), P0),
  'KB only':             (dict(FULL, lam=FULL['lam'], alpha=(0.0,), sk=(0,)), (0,)),
  'KB + LP':             (dict(FULL, sk=(0,)), (0,)),
  'KB + LP + balance':   (FULL, (0,)),
  'Full':                (FULL, P0),
}
ap = argparse.ArgumentParser(); ap.add_argument('--kb', default='kb'); ap.add_argument('--draws', default='d0'); ap.add_argument('--name', default='ablation_d0')
a = ap.parse_args(); rows = []
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/{a.kb}_{ds}_{a.draws}_{tg}.npz', allow_pickle=True); y = P.labels
        R = Runner(P.X, P.Y, kb['E'], kb['M'])
        for s in SEEDS:
            v, t = P.splits[s]
            for name, (g, pr) in VAR.items():
                pipeline.GRID.clear(); pipeline.GRID.update(g); pipeline.PROBE = pr
                for mi, mn in ((0, 'bacc'), (1, 'top1')):
                    cfg = R.select(y, v, mi); b, t1 = bacc_t(y[t], R.scores(*cfg).argmax(1)[t.tolist()], P.C)
                    rows.append(dict(dataset=ds, backbone=SHORT[tg], seed=s, variant=name, selected_by=mn, bacc=b, top1=t1, cfg=json.dumps(cfg)))
            print(ds, SHORT[tg], s, flush=True)
pd.DataFrame(rows).to_csv(f'results/{a.name}.csv', index=False)
