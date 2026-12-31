"""Re-apply each seed's selected ViaPainter configuration (exp_main, bAcc selection) to its test partition and record
(i) bAcc on test images whose painter is / is not in the KB, vs vanilla on the same images, and
(ii) per-class recall of vanilla, ViaPainter (inductive) and ViaPainter.  -> results/an_strata.csv, results/an_perclass.csv"""
import sys, os, json, glob; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import TAGS, SHORT, SEEDS
import data, textbank, zoo, names, entities
M = pd.concat([pd.read_csv(f) for f in glob.glob('results/exp_main_v2/*.csv')]); M = M[M.method != 'Ours']   # inductive rows; ViaPainter itself from the revision-1 re-run (no self-training)
M = pd.concat([M, pd.concat([pd.read_csv(f) for f in glob.glob('results/exp_main_r5/*.csv')])]); M = M[M.selected_by == 'bacc']
rows, pcs = [], []
def bacc(y, p, C, m): return float(np.mean([(p[m & (y == c)] == c).mean() for c in range(C) if (m & (y == c)).any()]))
for ds in ('wikiart', 'mp100k'):
    for tag in TAGS:
        X, Y, y, sp, A = data.pool(ds, tag); B = textbank.load(ds, tag); C = Y.shape[1]; inkb_all = entities.image_entity_in_kb(B['pkeys'], B['pvariants'], A)
        for s in SEEDS:
            v, t = sp[s]; cT = zoo.Ctx(X[t], Y[t], B, s); yt = y[t]; inkb = inkb_all[t]
            preds = {'Vanilla': Y[t].argmax(1)}
            for m in ('Ours', 'Ours (inductive)'):
                r = M[(M.dataset == ds) & (M.backbone == SHORT[tag]) & (M.seed == s) & (M.method == m)]
                cfg = tuple(json.loads(r.cfg.iloc[0])); preds[m] = zoo.ours(cT, cfg).argmax(1)
            for m, p in preds.items():
                rows.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, method=m, frac_inKB=inkb.mean(),
                                 bacc_inKB=bacc(yt, p, C, inkb), bacc_outKB=bacc(yt, p, C, ~inkb), bacc_all=bacc(yt, p, C, np.ones_like(inkb))))
                for c in range(C): pcs.append(dict(dataset=ds, backbone=SHORT[tag], seed=s, method=m, cls=c, recall=float((p[yt == c] == c).mean()), n=int((yt == c).sum())))
        print(ds, tag, flush=True)
_sfx = '_lex' if os.environ.get('ENTITY_LEXICAL') == '1' else ''
pd.DataFrame(rows).to_csv(f'results/an_strata{_sfx}.csv', index=False); pd.DataFrame(pcs).to_csv(f'results/an_perclass{_sfx}.csv', index=False)
r = pd.DataFrame(rows); print((r.groupby(['dataset', 'method'])[['frac_inKB', 'bacc_inKB', 'bacc_outKB', 'bacc_all']].mean() * 100).round(2))
