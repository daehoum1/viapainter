"""Controls / stress tests for the painter KB (bAcc-selected, 5 seeds, artist-disjoint):
  noTestPainters : every KB painter whose name matches a TEST-partition artist is deleted (per seed)
  noPoolPainters : every KB painter matching ANY pooled artist (val or test) is deleted
  shuffledMap    : painter->style rows permuted (same painters, same recognition, wrong styles)
Also logs, for the full KB, test bAcc on images whose painter is / is not in the KB."""
import sys, json, argparse; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd, torch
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
ap = argparse.ArgumentParser(); ap.add_argument('--kb', default='kb'); ap.add_argument('--draws', default='d0'); ap.add_argument('--name', default='controls_d0')
a = ap.parse_args(); rows = []
for ds in DATASETS:
    for tg in TAGS:
        P = Pool(ds, tg); kb = np.load(f'cache/{a.kb}_{ds}_{a.draws}_{tg}.npz', allow_pickle=True); y = P.labels
        A = np.array([norm(x) for x in P.artists()]); names = kb['names']
        pool_hit = kb_hits(names, set(A))
        rng = np.random.default_rng(0); Msh = kb['M'][rng.permutation(len(kb['M']))]
        variants = {'full': (kb['E'], kb['M']), 'noPoolPainters': (kb['E'][~pool_hit], kb['M'][~pool_hit]), 'shuffledMap': (kb['E'], Msh)}
        runners = {k: Runner(P.X, P.Y, *e) for k, e in variants.items()}
        inkb = np.isin(A, [k for (k, _), h in zip(match_keys(names), pool_hit) if h])
        for s in SEEDS:
            v, t = P.splits[s]
            test_hit = kb_hits(names, set(A[t]))
            runners['noTestPainters'] = Runner(P.X, P.Y, kb['E'][~test_hit], kb['M'][~test_hit])
            for k, R in runners.items():
                cfg = R.select(y, v, 0); S = R.scores(*cfg); p = S.argmax(1)
                b, t1 = bacc_t(y[t], p[t.tolist()], P.C)
                row = dict(dataset=ds, backbone=SHORT[tg], seed=s, variant=k, bacc=b, top1=t1, cfg=json.dumps(cfg),
                           kb_size=int(len(R.Ea)), removed=int(test_hit.sum()) if k == 'noTestPainters' else int(pool_hit.sum()) if k == 'noPoolPainters' else 0)
                if k == 'full':
                    ti, to = t[inkb[t]], t[~inkb[t]]
                    Yv = T(P.Y)
                    row.update(bacc_inKB=bacc_t(y[ti], p[ti.tolist()], P.C)[0], bacc_outKB=bacc_t(y[to], p[to.tolist()], P.C)[0],
                               van_inKB=bacc_t(y[ti], Yv.argmax(1)[ti.tolist()], P.C)[0], van_outKB=bacc_t(y[to], Yv.argmax(1)[to.tolist()], P.C)[0],
                               frac_test_inKB=float(inkb[t].mean()))
                rows.append(row)
            print(ds, SHORT[tg], s, ' '.join(f"{r['variant']}={100*r['bacc']:.1f}" for r in rows[-len(runners):]), flush=True)
            del runners['noTestPainters']
pd.DataFrame(rows).to_csv(f'results/{a.name}.csv', index=False)
