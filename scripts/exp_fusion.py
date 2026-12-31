"""Round-3 review (R1-2): fusion rule of Eq. (5). Everything else (grid over lambda, tau, refinement, selection) unchanged.
  geometric   p0^(1-l) pP^l (paper). Identical to interpolating log-probabilities/logits: softmax((1-l) log p0 + l log pP).
  arithmetic  (1-l) p0 + l pP
  max         normalized max(p0, pP) (lambda-free; the lambda grid then only switches painters on/off at l=0)
usage: exp_fusion.py <ds> <tag> -> results/exp_fusion/<ds>_<tag>.csv"""
import sys, os, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
import data, textbank, zoo, pipeline
from lab import SEEDS, SHORT
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_fusion', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag)
GEO = pipeline.fuse
def arith(Yv, Pa, lam):
    F = (1 - lam) * Yv + lam * Pa; return F / F.sum(1, keepdim=True)
def mx(Yv, Pa, lam):
    if lam == 0: return Yv
    F = torch.maximum(Yv, Pa); return F / F.sum(1, keepdim=True)
V = {'geometric (paper)': GEO, 'arithmetic': arith, 'max': mx}
rows = []
for s in SEEDS:
    v, t = splits[s]
    for lab, fn in V.items():
        pipeline.fuse = fn
        for mode in ('ind', 'full'):
            cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
            g = None if mode == 'full' else dict(pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=g, probe=zoo.PROBES if mode == 'full' else (0,))
            rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant=lab, mode=mode, bacc=b, top1=t1, cfg=json.dumps(cfg, default=str)))
            print(ds, SHORT[tag], s, lab, mode, f'{100*b:.2f}', flush=True)
    pipeline.fuse = GEO
    pd.DataFrame(rows).to_csv(f'results/exp_fusion/{ds}_{tag}.csv', index=False)
