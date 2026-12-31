"""Painter-level bootstrap on the held-out sets: resample whole painters (2,000 draws, shared across the five seeds),
recompute bAcc with painter multiplicities as image weights, average the ViaPainter - baseline difference over seeds.
-> results/an_bootstrap.csv (mean diff, 95% CI, fraction of draws > 0) per (dataset, backbone, baseline)."""
import sys, glob, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import data
from lab import SEEDS, SHORT, TAGS
rows = []; rng = np.random.default_rng(0); NB = 2000
for f in sorted(glob.glob('results/exp_heldout/pred/*.npz')):
    ds, tag = f.split('/')[-1][:-4].split('_', 1)
    z = dict(np.load(f))
    for f2 in [f.replace('exp_heldout/', d + '/') for d in ('exp_heldout_v2', 'exp_heldout_stata', 'exp_heldout_grid', 'exp_heldout_r5')]:
      if os.path.exists(f2):  # later re-runs supersede earlier predictions (entity-level KB, corrected and tuned StatA / TransCLIP, no self-training)
        z2 = dict(np.load(f2)); assert all((z2[k] == z[k]).all() for k in z2 if k.endswith('|idx') and k in z); z.update(z2)
    _, _, yh, ah, _ = data.heldout(ds, tag); C = int(yh.max()) + 1
    painters, pid = np.unique(ah, return_inverse=True)
    methods = sorted({k.split('|')[1] for k in z if not k.endswith('|idx')})
    if 'Ours' not in methods: continue
    W = np.stack([np.bincount(rng.integers(0, len(painters), len(painters)), minlength=len(painters)) for _ in range(NB)])  # NB x P
    def boot_bacc(pred, idx):
        n = np.zeros((len(painters), C)); h = np.zeros_like(n); np.add.at(n, (pid[idx], yh[idx]), 1); np.add.at(h, (pid[idx], yh[idx]), pred == yh[idx])
        d = W @ n
        with np.errstate(invalid='ignore', divide='ignore'): return np.nanmean((W @ h) / np.where(d > 0, d, np.nan), 1)
    for m in methods:
        if m == 'Ours': continue
        diffs = []
        for s in SEEDS:
            if f'{s}|{m}' not in z: continue
            idx = z[f'{s}|idx']; diffs.append(boot_bacc(z[f'{s}|Ours'], idx) - boot_bacc(z[f'{s}|{m}'], idx))
        if not diffs: continue
        d = np.mean(diffs, 0)
        rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), baseline=m, n_seeds=len(diffs), mean=100 * d.mean(), lo=100 * np.percentile(d, 2.5), hi=100 * np.percentile(d, 97.5), p_gt0=(d > 0).mean()))
    print(ds, tag, flush=True)
r = pd.DataFrame(rows); r.to_csv('results/an_bootstrap.csv', index=False); print(r.round(2).to_string())
