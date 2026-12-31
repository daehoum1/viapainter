"""Realistic test conditions (Reviewer 2, Major 3; cf. StatA): the test partition is altered while every configuration is
still selected on the ordinary validation partition (the method does not know about the shift).
  classes 50% / 25% : only a random half / quarter of the styles is present in the test set (effective classes K_eff < C)
  long tail (x20)   : test resampled so class sizes decay geometrically, largest/smallest = 20, random class order
Metrics over the classes present. Methods: Vanilla, ZLaP, TransCLIP, CGPR, ViaPainter (inductive), ViaPainter without
balancing, ViaPainter. usage: exp_shift.py <ds> <tag> -> results/exp_shift/<ds>_<tag>.csv"""
import sys, os, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_shift', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag); C = Y.shape[1]; rows = []
def scen(t, s):
    rng = np.random.default_rng(1000 + s); out = {}
    for frac in (0.5, 0.25):
        keep = rng.choice(C, max(2, int(round(frac * C))), replace=False); out[f'classes {int(100*frac)}%'] = t[np.isin(y[t], keep)]
    order = rng.permutation(C); n_max = min(np.bincount(y[t], minlength=C)); sizes = {}
    for r, c in enumerate(order): sizes[c] = max(5, int(round(n_max * (1 / 20) ** (r / (C - 1)))))
    out['long tail (x20)'] = np.concatenate([rng.choice(t[y[t] == c], sizes[c], replace=False) for c in range(C)])
    return out
def bacc_present(S, yy):
    p = np.asarray(S).argmax(1); cs = np.unique(yy)
    return float(np.mean([(p[yy == c] == c).mean() for c in cs])), float((p == yy).mean())
for s in SEEDS:
    v, t = splits[s]; cV = zoo.Ctx(X[v], Y[v], B, s)
    cfgs = {}
    for m in ('ZLaP', 'CGPR'): cfgs[m] = zoo.select_and_test(m, cV, y[v], zoo.Ctx(X[v][:50], Y[v][:50], B, s), y[v][:50])[0]
    cT0 = zoo.Ctx(X[t], Y[t], B, s)
    import tta_grid as G; clf, sc = B['clf'], float(B['scale']); PV = G.Prep(cV.X, clf, sc)   # revision 1: TransCLIP and StatA tuned on validation
    for h in G.GRID: cfgs[h] = G.select(G.sweep(PV, h, y[v], C), h)
    cfgs['Ours'] = zoo.ours_select(cV, y[v], cT0, y[t], 'bacc')[0]
    cfgs['Ours (inductive)'] = zoo.ours_select(cV, y[v], cT0, y[t], 'bacc', grid=dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,)), probe=(0,))[0]
    cfgs['Ours (no balancing)'] = zoo.ours_select(cV, y[v], cT0, y[t], 'bacc', grid=dict(zoo.pipeline.GRID_V2, sk=(0,)))[0]
    ind = cfgs['Ours (inductive)'][:2]; fused = lambda c: np.log(zoo.ours(c, (*ind, 0.0, 0, 0)) + 1e-9)
    cfgs['Ours-KB+StatA'] = G.select(G.sweep(G.Prep(cV.X, clf, sc, init=fused(cV)), 'StatA', y[v], C), 'StatA')
    for name, tt in [('standard', t)] + list(scen(t, s).items()):
        cT = zoo.Ctx(X[tt], Y[tt], B, s); yy = y[tt]
        res = {'Vanilla': Y[tt], 'ZLaP': zoo.zlap(cT, cfgs['ZLaP']), **{h: G.run_one(G.Prep(cT.X, clf, sc), h, cfgs[h]).cpu().numpy() for h in G.GRID}, 'CGPR': zoo.cgpr(cT, cfgs['CGPR'])}
        for m in ('Ours (inductive)', 'Ours (no balancing)', 'Ours'): res[m] = zoo.ours(cT, cfgs[m])
        res['Ours-KB+StatA'] = G.run_one(G.Prep(cT.X, clf, sc, init=fused(cT)), 'StatA', cfgs['Ours-KB+StatA']).cpu().numpy()
        for m, S in res.items():
            b, t1 = bacc_present(S, yy)
            rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, scenario=name, method=m, bacc=b, top1=t1, n=len(tt), k_eff=len(np.unique(yy))))
    print(ds, SHORT[tag], s, flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_shift/{ds}_{tag}.csv', index=False)
