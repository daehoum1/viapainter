"""Dependence on validation labels (kbmix, bAcc):
  val10      : selection on a random 10% of each seed's validation partition (class-stratified)
  xfer_fixed : NO selection: one fixed config = the modal config selected on the OTHER dataset (all backbones, seeds)
  default    : NO selection: a hand-fixed default (tau=0.01, lam=0.7, alpha=0.5, balance on, probe 200)"""
import sys, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from collections import Counter
from lab import *; from pipeline import Runner; from methods import bacc_t
main = pd.read_csv('results/main_kbmix.csv'); main = main[main.selected_by == 'bacc']
modal = {ds: tuple(Counter(tuple(json.loads(c)) for c in main[main.dataset != ds].cfg).most_common(1)[0][0]) for ds in DATASETS}
print('transferred configs', modal); rows = []
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/kbmix_{ds}_U_{tg}.npz'); y = P.labels; R = Runner(P.X, P.Y, kb['E'], kb['M'])
        for s in SEEDS:
            v, t = P.splits[s]; rng = np.random.default_rng(s)
            v10 = np.concatenate([rng.permutation(v[y[v] == c])[:max(1, int(round(0.1 * (y[v] == c).sum())))] for c in range(P.C)])
            for name, cfg in (('val10', R.select(y, v10, 0)), ('xfer_fixed', modal[ds]), ('default', (0.01, 0.7, 0.5, 1, 200))):
                b, t1 = bacc_t(y[t], R.scores(*cfg).argmax(1)[t.tolist()], P.C)
                rows.append(dict(dataset=ds, backbone=SHORT[tg], seed=s, variant=name, bacc=b, top1=t1, cfg=json.dumps(cfg), n_val=len(v10) if name == 'val10' else 0))
        print(ds, SHORT[tg], flush=True)
d = pd.DataFrame(rows); d.to_csv('results/budget_kbmix.csv', index=False)
print((d.groupby(['dataset', 'variant']).bacc.mean() * 100).unstack().round(2))
