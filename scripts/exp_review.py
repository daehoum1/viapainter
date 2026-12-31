"""Review-round experiments (artist-disjoint pool, 5 seeds, val bAcc selection, run on test alone).
  M1  KB without ANY artist of the full WikiArt or MP100k metadata (1,731 artists)       variant 'no dataset artist at all'
  M2  CHiLS with the painter KB as its subclass set (its own reweighting rule, inductive) method  'CHiLS-painters'
  M5  test set processed in random batches of B images (config selected on full validation)  'batch B'
  M6  cleaned KB: parenthetical/studio/workshop entries dropped, shorter duplicate names dropped
  M7  painter template: single 'a painting by {}', bare name, 'a photo of {}'
  M8  Opus 5.5 draw (when cache/kb_<ds>_o0_* exists)
usage: exp_review.py <ds> <tag> -> results/exp_review/<ds>_<tag>.csv"""
import sys, os, json, re; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo, names, entities
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_review', exist_ok=True)
X, Y, y, splits, arts = data.pool(ds, tag); B = textbank.load(ds, tag); Xe = np.load(f'cache/textbank_extra/{ds}_{tag}.npz')
pE, pM, pn = B['pE'], B['pM'], [str(n) for n in B['pnames']]; C = Y.shape[1]
allart = set(json.load(open('results/all_dataset_artists.json')))
pk, pv = B['pkeys'], B['pvariants']
nodata = ~entities.kb_entity_hits(pk, pv, allart)
BADRE = r'\(|\bstudio\b|\bworkshop\b|\bcircle of\b|\bfollower\b|\batelier\b'
bad = np.array([all(re.search(BADRE, x.lower()) for x in v.split('|')) for v in pv]); dup = np.zeros(len(pn), bool)
clean = ~bad
V = {'no dataset artist at all': (pE[nodata], pM[nodata]), 'cleaned KB': (pE[clean], pM[clean]),
     'template: single': (Xe['single_ent'], pM), 'template: bare name': (Xe['bare_ent'], pM), 'template: a photo of': (Xe['photo_ent'], pM)}
o0 = f'cache/kb_{ds}_o0_{tag}.npz'
if os.path.exists(o0):
    z = np.load(o0, allow_pickle=True); c = entities.canon([str(n) for n in z['names']], z['E'], z['M'].astype(float)); V['KB: Opus 5.5 draw'] = (c['E'], (c['Mc'] / c['Mc'].sum(1, keepdims=True)).astype(np.float32))
meta = dict(n_kb=len(pn), n_nodata=int(nodata.sum()), n_clean=int(clean.sum()), n_bad=int(bad.sum()), n_dup=int(dup.sum()))
print(meta, flush=True)

def chils_painters(ctx, cfg):
    """CHiLS rule with (painter, style) listings as subclasses: p_sub over all listings, times p0(parent), argmax parent."""
    E, own = ctx.get('chp', lambda: (np.repeat(pE, (pM > 0).sum(1), 0), np.concatenate([np.where(r > 0)[0] for r in pM])))
    psub = zoo.softmax(float(ctx.B['scale']) * ctx.cos(E)); rw = psub * ctx.Y[:, own]
    out = np.stack([rw[:, own == c].max(1) if (own == c).any() else np.zeros(len(rw)) for c in range(ctx.C)], 1)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)

rows = []
for s in SEEDS:
    v, t = splits[s]; cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    b, t1 = zoo.bacc_top1(chils_painters(cT, None), y[t], C)
    rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant='CHiLS-painters (inductive)', mode='ind', bacc=b, top1=t1, **meta))
    for lab, (E, M) in V.items():
        for mode in ('ind', 'full'):
            kw = dict(EM=(E, M), key=lab)
            g = None if mode == 'full' else dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=g, probe=zoo.PROBES if mode == 'full' else (0,), **kw)
            rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant=lab, mode=mode, bacc=b, top1=t1, kb_size=len(E), cfg=json.dumps(cfg), **meta))
    # M5: transduction on batches of the test partition, configuration selected on the full validation partition
    cfg, _, _ = zoo.ours_select(cV, y[v], cT, y[t], 'bacc'); rng = np.random.default_rng(s)
    for Bsz in (50, 200, 1000, 5000):
        perm = rng.permutation(len(t)); pred = np.empty(len(t), int)
        for i in range(0, len(t), Bsz):
            ix = perm[i:i + Bsz]
            if len(ix) < 20: ix = perm[max(0, len(t) - Bsz):]  # tiny tail: re-run with the last full-size window
            cB = zoo.Ctx(X[t][ix], Y[t][ix], B, s); cB_cfg = cfg if len(ix) > 30 else cfg[:2] + (0.0, 0, 0)
            pred[ix] = zoo.ours(cB, cB_cfg).argmax(1)
        b, t1 = zoo.bacc_top1(np.eye(C)[pred], y[t], C)
        rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, variant=f'batch {Bsz}', mode='full', bacc=b, top1=t1, cfg=json.dumps(cfg), **meta))
    print(ds, SHORT[tag], s, ' '.join(f"{r['variant']}/{r['mode']}={100*r['bacc']:.1f}" for r in rows[-(2 * len(V) + 5):]), flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_review/{ds}_{tag}.csv', index=False)
