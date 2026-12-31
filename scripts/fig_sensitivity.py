"""Sensitivity of the inductive painter evidence to tau and lambda: test bAcc gain over vanilla (lambda=0), mean over
4 backbones x 5 seeds, per dataset. Diverging map (gain blue, loss red, gray at zero) because values cross zero; every cell labelled."""
import glob, pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
d = pd.concat([pd.read_csv(f) for f in glob.glob('results/exp_sens/*.csv')])
cmap = LinearSegmentedColormap.from_list('div', ['#a3302f', '#e34948', '#f3b9b8', '#f0efec', '#cde2fb', '#3987e5', '#104281'])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
GL = {}
for ds in ('wikiart', 'mp100k'):
    x = d[d.dataset == ds]; base = x[x.lam == 0].groupby(['backbone', 'seed']).bacc.mean(); x = x.set_index(['backbone', 'seed'])
    x['gain'] = (x.bacc - base.reindex(x.index).values) * 100; g = x.reset_index().groupby(['tau', 'lam']).gain.mean().unstack('lam'); GL[ds] = g[[c for c in g.columns if c > 0]]
vpos = max(np.nanmax(g.values) for g in GL.values()); vneg = min(np.nanmin(g.values) for g in GL.values())
for ax, ds, title in zip(axes, ('wikiart', 'mp100k'), ('WikiArt', 'MP100k')):
    x = d[d.dataset == ds]; base = x[x.lam == 0].groupby(['backbone', 'seed']).bacc.mean()
    x = x.set_index(['backbone', 'seed']); x['gain'] = (x.bacc - base.reindex(x.index).values) * 100
    g = x.reset_index().groupby(['tau', 'lam']).gain.mean().unstack('lam'); g = g[[c for c in g.columns if c > 0]]
    vmax = vpos; im = ax.imshow(g.values, cmap=cmap, aspect='auto', norm=TwoSlopeNorm(0, min(vneg, -1), vpos))
    ax.set_xticks(range(g.shape[1])); ax.set_xticklabels([f'{c:g}' for c in g.columns], fontsize=7)
    ax.set_yticks(range(g.shape[0])); ax.set_yticklabels([f'{t:g}' for t in g.index], fontsize=7)
    ax.set_xlabel('$\\lambda$ (weight of painter evidence)', fontsize=7.5); ax.set_ylabel('$\\tau$', fontsize=8); ax.set_title(f'{title}: bAcc gain over vanilla', fontsize=8.5)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]; ax.text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=6, color='white' if (v > 0.6 * vpos or v < 0.6 * vneg) else '#0b0b0b')
    print(ds, 'max gain %.1f at' % np.nanmax(g.values), g.stack().idxmax(), 'min %.1f' % np.nanmin(g.values))
plt.tight_layout(); plt.savefig('paper/figures/sensitivity.pdf', bbox_inches='tight'); plt.savefig('results/sensitivity.png', dpi=120, bbox_inches='tight')
