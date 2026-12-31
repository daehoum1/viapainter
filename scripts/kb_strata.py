"""Re-evaluate the selected full-method configs and split test bAcc by whether the image's painter
appears in the KB (name match), per seed; vs vanilla on the same images."""
import sys, json; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
from lab import *; from pipeline import Runner; from methods import bacc_t, T
from encode_kb import norm
def match_keys(names):
    out = []
    for n in names:
        k = norm(str(n)); tk = k.split()
        out.append((k, (tk[0], tk[-1]) if len(tk) > 1 else (k, k)))
    return out
def kb_hits(kb_names, artist_set):
    aset = set(artist_set); fl = {(a.split()[0], a.split()[-1]) for a in aset if len(a.split()) > 1}
    return np.array([k in aset or fl_ in fl for k, fl_ in match_keys(kb_names)])
f, kind, dr = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_csv(f); d = d[d.selected_by == 'bacc']; rows = []
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/{kind}_{ds}_{dr}_{tg}.npz', allow_pickle=True); y = P.labels
        A = np.array([norm(x) for x in P.artists()]); hit = kb_hits(kb['names'], set(A))
        inkb = np.isin(A, [k for (k, _), h in zip(match_keys(kb['names']), hit) if h])
        R = Runner(P.X, P.Y, kb['E'], kb['M']); Yv = T(P.Y).argmax(1)
        for s in SEEDS:
            v, t = P.splits[s]; cfg = json.loads(d[(d.dataset == ds) & (d.backbone == SHORT[tg]) & (d.seed == s)].cfg.iloc[0])
            p = R.scores(*cfg).argmax(1)
            for name, idx in (('in', t[inkb[t]]), ('out', t[~inkb[t]])):
                rows.append(dict(dataset=ds, backbone=SHORT[tg], seed=s, stratum=name, frac=len(idx) / len(t),
                                 ours=bacc_t(y[idx], p[idx.tolist()], P.C)[0], vanilla=bacc_t(y[idx], Yv[idx.tolist()], P.C)[0]))
r = pd.DataFrame(rows); r['gain'] = r.ours - r.vanilla
print((r.groupby(['dataset', 'stratum'])[['frac', 'vanilla', 'ours', 'gain']].mean() * 100).round(2).to_string())
r.to_csv(f.replace('.csv', '_kbstrata.csv'), index=False)
