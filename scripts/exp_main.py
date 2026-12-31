"""Main comparison, artist-disjoint pool splits (5 seeds), every method selected on val and run on test only.
usage: exp_main.py <dataset> <tag> [methods comma list] [--seeds ...] -> results/exp_main/<ds>_<tag>.csv (appends)"""
import sys, os, json, time, argparse; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from lab import Pool, SEEDS, SHORT
import textbank, zoo
ap = argparse.ArgumentParser(); ap.add_argument('dataset'); ap.add_argument('tag'); ap.add_argument('--methods', default=','.join(zoo.METHODS))
ap.add_argument('--seeds', default=','.join(map(str, SEEDS))); ap.add_argument('--out', default='results/exp_main'); ap.add_argument('--protocol', default='artist')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
import data
X_, Y_, y, splits_, _ = data.pool(a.dataset, a.tag); B = textbank.load(a.dataset, a.tag); rows = []
if a.protocol == 'image': splits_ = data.image_level_splits(y)
out = f'{a.out}/{a.dataset}_{a.tag}.csv'
for s in map(int, a.seeds.split(',')):
    v, t = splits_[s]
    cV, cT = zoo.Ctx(X_[v], Y_[v], B, s), zoo.Ctx(X_[t], Y_[t], B, s)
    for mname in a.methods.split(','):
        for metric in ('bacc', 'top1'):
            t0 = time.time()
            cfg, b, t1 = zoo.run(mname, cV, y[v], cT, y[t], metric)
            rows.append(dict(dataset=a.dataset, backbone=SHORT.get(a.tag, a.tag), seed=s, method=mname, selected_by=metric,
                             bacc=b, top1=t1, cfg=json.dumps(cfg, default=str), secs=time.time() - t0))
            print(f'{a.dataset} {SHORT.get(a.tag, a.tag)} {s} {mname:18s} {metric} bAcc={100*b:.2f} top1={100*t1:.2f} ({time.time()-t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
