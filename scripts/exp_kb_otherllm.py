"""Round-3 review (R2, optional): does the gain depend on the Claude family? KB from one draw of the open-weight
Qwen2.5-7B-Instruct (same prompt, N=100 per style, list membership only, entity-level canonicalization), compared with one
Claude Sonnet 5 draw of the same size (d0, N=100) through the same pipeline and selection, 5 artist-disjoint seeds.
usage: exp_kb_otherllm.py <ds> <tag> -> results/exp_kb_otherllm/<ds>_<tag>.csv"""
import sys, os, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo, entities
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_kb_otherllm', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag)
V, meta = {}, {}
for draw, lab in (('q0', 'Qwen2.5-7B-Instruct draw'), ('d0', 'Claude Sonnet 5 draw (d0)')):
    z = np.load(f'cache/kb_{ds}_{draw}_{tag}.npz', allow_pickle=True); names = [str(n) for n in z['names']]
    c = entities.canon(names, z['E'], z['M'].astype(float))
    V[lab] = (c['E'], (c['Mc'] / c['Mc'].sum(1, keepdims=True)).astype(np.float32))
    meta[lab] = dict(names=len(names), entities=len(c['keys']), resolved=float(np.mean([not str(k).startswith('s:') for k in c['keys']])))
print(meta, flush=True)
rows = []
for s in SEEDS:
    v, t = splits[s]
    for lab, (E, M) in V.items():
        for mode in ('ind', 'full'):
            cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
            g = None if mode == 'full' else dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=g, probe=zoo.PROBES if mode == 'full' else (0,), EM=(E, M), key=lab)
            rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant=lab, mode=mode, bacc=b, top1=t1, **{f'kb_{k}': v_ for k, v_ in meta[lab].items()}))
            print(ds, SHORT[tag], s, lab, mode, f'{100*b:.2f}', flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_kb_otherllm/{ds}_{tag}.csv', index=False)
