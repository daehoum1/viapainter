"""Round-2 review (R1 1.2): the prior estimate of the prior-aware target. With the mean prediction as both source prior and
initialization the Saerens recursion is a fixed point, so rho_hat = mean prediction exactly (checked numerically here).
Compared targets for the prior-aware Sinkhorn step (everything else, grid and selection unchanged):
  'mean prediction' : r ~ sqrt(u * fbar)                         (= the paper's ViaPainter)
  'EM, uniform source': rho_hat from Saerens EM with source prior u, iterated to convergence; r ~ sqrt(u * rho_hat)
  'EM, uniform source, full': r = rho_hat (no geometric compromise)
usage: exp_em.py <ds> <tag> -> results/exp_em/<ds>_<tag>.csv"""
import sys, os, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
import data, textbank, zoo, pipeline
from lab import SEEDS, SHORT
from methods import T
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_em', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag)
ORIG = pipeline.blend_prior
def em_uniform(P, full=False, iters=1000, tol=1e-8):
    P = T(P).double(); C = P.shape[1]; u = torch.full((C,), 1.0 / C, dtype=P.dtype, device=P.device); pri = u.clone()
    for _ in range(iters):
        Q = P * (pri / u)[None]; Q = Q / Q.sum(1, keepdim=True); new = Q.mean(0)
        if (new - pri).abs().max() < tol: pri = new; break
        pri = new
    r = pri if full else (pri * u) ** 0.5
    return (r / r.sum()).float().cpu().numpy()
P = torch.softmax(torch.randn(2000, Y.shape[1]) * 3, 1).numpy(); m = P.mean(0); ref = np.sqrt(m / len(m)); ref /= ref.sum()
assert np.abs(ORIG(P) - ref).max() < 1e-5, 'EM recursion is not the fixed point'
V = {'mean prediction': ORIG, 'EM, uniform source': em_uniform, 'EM, uniform source, full': lambda P: em_uniform(P, full=True)}
rows = []
for s in SEEDS:
    v, t = splits[s]
    for lab, fn in V.items():
        pipeline.blend_prior = fn
        cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
        cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc')
        rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant=lab, bacc=b, top1=t1, cfg=json.dumps(cfg, default=str)))
        print(ds, SHORT[tag], s, lab, f'{100*b:.2f}', cfg, flush=True)
    pipeline.blend_prior = ORIG
    pd.DataFrame(rows).to_csv(f'results/exp_em/{ds}_{tag}.csv', index=False)
