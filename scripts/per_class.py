"""Per-style recall: vanilla vs final (kbmix, bAcc-selected cfg), mean over 5 seeds x 4 backbones."""
import sys, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import *; from pipeline import Runner
d = pd.read_csv('results/main_kbmix.csv'); d = d[d.selected_by == 'bacc']; rows = []
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/kbmix_{ds}_U_{tg}.npz'); y = P.labels; R = Runner(P.X, P.Y, kb['E'], kb['M'])
        for s in SEEDS:
            v, t = P.splits[s]; cfg = json.loads(d[(d.dataset == ds) & (d.backbone == SHORT[tg]) & (d.seed == s)].cfg.iloc[0])
            p = R.scores(*cfg).argmax(1).cpu().numpy(); pv = P.Y.argmax(1)
            for c in range(P.C):
                m = t[y[t] == c]; rows.append(dict(dataset=ds, style=P.class_names[c], vanilla=(pv[m] == c).mean(), ours=(p[m] == c).mean()))
r = pd.DataFrame(rows).groupby(['dataset', 'style'])[['vanilla', 'ours']].mean() * 100; r['gain'] = r.ours - r.vanilla
print(r.round(1).sort_values(['dataset', 'gain']).to_string()); r.round(2).to_csv('results/per_class_kbmix.csv')
