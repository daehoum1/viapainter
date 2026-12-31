"""What in the painter KB carries the gain? Every variant is run through the SAME pipeline (full = transductive,
ind = painter evidence fused with the class-name score only), val-selected per seed, artist-disjoint pool.
usage: exp_mechanism.py <ds> <tag> -> results/exp_mech/<ds>_<tag>.csv"""
import sys, os, json, time; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo, names, entities
ds, tag = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else 'results/exp_mech'; ONLY = sys.argv[4].split(',') if len(sys.argv) > 4 else None; os.makedirs(OUT, exist_ok=True)
X, Y, y, splits, arts = data.pool(ds, tag); B = textbank.load(ds, tag)
pE, pM, pn = B['pE'], B['pM'], B['pnames']; pk, pv = B['pkeys'], B['pvariants']
onehot = lambda own, C: np.eye(C)[own]
C = Y.shape[1]; rng = np.random.default_rng(0)
V = {'full KB': (pE, pM),
     'fictitious painter names': (B['fE'], pM),
     'shuffled painter->style map': (pE, pM[rng.permutation(len(pM))]),
     'no pooled painter in KB (strict)': (pE[~entities.kb_entity_hits(pk, pv, arts)], pM[~entities.kb_entity_hits(pk, pv, arts)]),
     'entity: CHiLS sub-categories': (B['chils'], onehot(B['chils_owner'], C)),
     'entity: DCLIP descriptors': (B['dclip'], onehot(B['dclip_owner'], C)),
     'entity: CGPR concepts': (B['cgpr'], onehot(B['cgpr_owner'], C))}
if tag in data.TAGS:
    for kb, lab in (('kb_{ds}_d0+d1+d2', 'map: list membership only'), ('kbdist_{ds}_U', 'map: LLM distribution only'),
                    ('kb_{ds}_d0', 'KB: single draw d0'), ('kb_{ds}_d1', 'KB: single draw d1'), ('kb_{ds}_d2', 'KB: single draw d2'),
                    ('kb_{ds}_h0', 'KB: Haiku 4.5 draw'), ('kb_{ds}_t10', 'KB: 10 per style'), ('kb_{ds}_t25', 'KB: 25 per style'), ('kb_{ds}_t50', 'KB: 50 per style')):
        z = np.load(f'cache/{kb.format(ds=ds)}_{tag}.npz', allow_pickle=True); c = entities.canon([str(n) for n in z['names']], z['E'], z['M'].astype(float))
        V[lab] = (c['E'], (c['Mc'] / c['Mc'].sum(1, keepdims=True)).astype(np.float32))
rows = []
for s in SEEDS:
    v, t = splits[s]
    cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    test_hit = entities.kb_entity_hits(pk, pv, arts[t])
    variants = dict(V); variants['no test painter in KB'] = (pE[~test_hit], pM[~test_hit])
    for lab, (E, M) in variants.items():
        if ONLY and lab not in ONLY: continue
        for mode in ('full', 'ind'):
            kw = dict(EM=(E, M), key=lab)
            if mode == 'full': cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', **kw)
            else: cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,)), probe=(0,), **kw)
            rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, variant=lab, mode=mode, bacc=b, top1=t1, kb_size=len(E), cfg=json.dumps(cfg)))
        print(ds, SHORT.get(tag, tag), s, lab, f"full={100*rows[-2]['bacc']:.2f} ind={100*rows[-1]['bacc']:.2f} |KB|={len(E)}", flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/{ds}_{tag}.csv', index=False)
