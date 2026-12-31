"""Component ablation, label budget and (tau, lambda) sensitivity for our method (artist-disjoint pool, 5 seeds, val bAcc selection).
usage: exp_ablation.py <ds> <tag> -> results/exp_abl/<ds>_<tag>.csv, results/exp_sens/<ds>_<tag>.csv"""
import sys, os, json, itertools; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_abl', exist_ok=True); os.makedirs('results/exp_sens', exist_ok=True)
X, Y, y, splits, arts = data.pool(ds, tag); B = textbank.load(ds, tag); G = zoo.pipeline.GRID_V2
A = {  # name: (stage-1 grid, probe sizes)
    'no painter evidence (refinement only)': (dict(G, lam=(0.0,)), (0,)),
    'painter evidence only (lambda=1, inductive)': (dict(G, lam=(1.0,), alpha=(0.0,), sk=(0,)), (0,)),
    'hard painter (tau=1e-4), fused, inductive': (dict(G, tau=(1e-4,), alpha=(0.0,), sk=(0,)), (0,)),
    'fused, inductive': (dict(G, alpha=(0.0,), sk=(0,)), (0,)),
    '+ label propagation': (dict(G, sk=(0,)), (0,)),
    '+ uniform balancing': (dict(G, sk=(0, 1)), (0,)),
    '+ prior-aware balancing (full)': (dict(G), (0,)),
    '+ self-training (not used)': (dict(G), (0, 200, 400)),
}
rows, sens = [], []
DEFAULT = zoo.NOLABEL_CFG
for s in SEEDS:
    v, t = splits[s]; cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for name, (g, pr) in A.items():
        for metric in ('bacc', 'top1'):
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], metric, grid=g, probe=pr)
            rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, variant=name, selected_by=metric, bacc=b, top1=t1, cfg=json.dumps(cfg)))
    # label budget
    rng = np.random.default_rng(s)
    for frac in (0.01, 0.05, 0.10):
        vv = np.concatenate([rng.permutation(v[y[v] == c])[:max(1, int(round(frac * (y[v] == c).sum())))] for c in range(Y.shape[1])])
        cS = zoo.Ctx(X[vv], Y[vv], B, s); cfg, b, t1 = zoo.ours_select(cS, y[vv], cT, y[t], 'bacc')
        rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, variant=f'labels: {int(100*frac)}% of validation', selected_by='bacc', bacc=b, top1=t1, cfg=json.dumps(cfg), n_val=len(vv)))
    St = zoo.ours(cT, DEFAULT); b, t1 = zoo.bacc_top1(St, y[t], Y.shape[1])
    rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, variant='labels: none (fixed default config)', selected_by='none', bacc=b, top1=t1, cfg=json.dumps(DEFAULT)))
    # sensitivity: inductive fused score over (tau, lambda), test bAcc
    for tau, lam in itertools.product((0.002, 0.005, 0.01, 0.02, 0.05), (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)):
        b, t1 = zoo.bacc_top1(zoo.ours(cT, (tau, lam, 0.0, 0, 0)), y[t], Y.shape[1])
        sens.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, tau=tau, lam=lam, bacc=b, top1=t1))
    print(ds, SHORT.get(tag, tag), s, 'done', flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_abl/{ds}_{tag}.csv', index=False); pd.DataFrame(sens).to_csv(f'results/exp_sens/{ds}_{tag}.csv', index=False)
