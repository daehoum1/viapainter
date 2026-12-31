"""Independent held-out evaluation: configs selected on the artist-disjoint pool validation partition (seed s),
then applied transductively to the ORIGINAL TRAIN split, which was never used during development.
WikiArt: 47,559 images / 368 painters, sharing no painter with the pool.
MP100k : train images whose painter is not in that seed's validation partition (painters may recur in the pool test).
usage: exp_heldout.py <ds> <tag> [--methods] -> results/exp_heldout/<ds>_<tag>.csv; also saves test predictions for bootstrap."""
import sys, os, json, time, argparse; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import SEEDS, SHORT
import data, textbank, zoo
ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('tag'); ap.add_argument('--methods', default=','.join(zoo.METHODS))
ap.add_argument('--out', default='results/exp_heldout'); ap.add_argument('--strict', action='store_true'); a = ap.parse_args(); os.makedirs(a.out + '/pred', exist_ok=True)
Xp, Yp, yp, sp, ap_ = data.pool(a.dataset, a.tag)
Xh, Yh, yh, ah, _ = data.heldout(a.dataset, a.tag)
B = textbank.load(a.dataset, a.tag); rows = []; preds = {}
import names, entities
KW = {}
if a.strict:  # delete from the KB every painter who appears ANYWHERE in the dataset (pool or held-out)
    KW = dict(mask=~entities.kb_entity_hits(B['pkeys'], B['pvariants'], set(ah) | set(ap_))); a.out += '_strict'; os.makedirs(a.out + '/pred', exist_ok=True)
    print('strict KB:', int(KW['mask'].sum()), 'of', len(KW['mask']), 'painters kept', flush=True)
for s in SEEDS:
    v, _t = sp[s]
    keep = ~np.isin(ah, np.unique(ap_[v])); H = np.where(keep)[0]
    cV, cH = zoo.Ctx(Xp[v], Yp[v], B, s), zoo.Ctx(Xh[H], Yh[H], B, s)
    for m in a.methods.split(','):
        for metric in ('bacc', 'top1'):
            t0 = time.time(); cfg, b, t1 = zoo.run(m, cV, yp[v], cH, yh[H], metric, **(KW if m.startswith('Ours') else {}))
            rows.append(dict(dataset=a.dataset, backbone=SHORT.get(a.tag, a.tag), seed=s, method=m, selected_by=metric, bacc=b, top1=t1,
                             n_heldout=len(H), cfg=json.dumps(cfg, default=str)))
            if metric == 'bacc': preds[f'{s}|{m}'] = zoo.LAST_PRED.astype(np.int16); preds[f'{s}|idx'] = H
            print(f'{a.dataset} {SHORT.get(a.tag, a.tag)} {s} {m:18s} {metric} bAcc={100*b:.2f} top1={100*t1:.2f} n={len(H)} ({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(f'{a.out}/{a.dataset}_{a.tag}.csv', index=False)
    np.savez_compressed(f'{a.out}/pred/{a.dataset}_{a.tag}.npz', **preds)
