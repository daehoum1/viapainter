"""Per-style recall change of ViaPainter over vanilla (mean over 4 backbones x 5 artist-disjoint seeds). Diverging:
gain = blue #2a78d6, loss = red #e34948 (reference palette), zero line gray; values labelled directly."""
import sys; sys.path.insert(0, 'src')
import pandas as pd, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from lab import Pool, TAGS
d = pd.read_csv('results/an_perclass.csv'); d = d[d.method.isin(['Vanilla', 'Ours'])]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.3), gridspec_kw=dict(width_ratios=[15, 20], wspace=0.95))
for ax, ds, title in zip(axes, ('wikiart', 'mp100k'), ('WikiArt', 'MP100k')):
    cn = Pool(ds, TAGS[0]).class_names
    p = d[d.dataset == ds].groupby(['method', 'cls']).recall.mean().unstack(0) * 100
    delta = (p['Ours'] - p['Vanilla']).sort_values(); names = [cn[i].replace('Mannerism (Late Renaissance)', 'Mannerism').replace('Naïve Art (Primitivism)', 'Naïve Art').replace('Art Nouveau (Modern)', 'Art Nouveau').replace('Art Nouveau Modern', 'Art Nouveau') for i in delta.index]
    cols = ['#2a78d6' if x >= 0 else '#e34948' for x in delta.values]
    y = np.arange(len(delta)); ax.barh(y, delta.values, color=cols, height=0.7)
    ax.axvline(0, color='#8a8986', lw=0.8)
    for yi, x in zip(y, delta.values):
        ax.text(x + (0.8 if x >= 0 else -0.8), yi, f'{x:+.1f}', va='center', ha='left' if x >= 0 else 'right', fontsize=6.5, color='#0b0b0b')
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7); ax.set_title(title, fontsize=9)
    ax.set_xlabel('Recall change (points)', fontsize=7.5); ax.tick_params(axis='x', labelsize=7)
    lo, hi = delta.min(), delta.max(); ax.set_xlim(lo - 13, hi + 10)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.grid(axis='x', color='#e6e5e1', lw=0.6); ax.set_axisbelow(True)
plt.savefig('paper/figures/perclass.pdf', bbox_inches='tight'); plt.savefig('results/perclass.png', dpi=120, bbox_inches='tight')
for ds in ('wikiart', 'mp100k'):
    p = d[d.dataset == ds].groupby(['method', 'cls']).recall.mean().unstack(0) * 100; dd = p['Ours'] - p['Vanilla']
    print(ds, 'gains', int((dd > 0).sum()), 'of', len(dd), 'min %.1f max %.1f' % (dd.min(), dd.max()))
