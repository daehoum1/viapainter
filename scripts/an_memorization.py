"""M1: does the LLM map reproduce the datasets' own artist-level labels?
For every pooled painter who is in the KB: dominant style under the LLM map vs the painter's majority label in the dataset.
Reported with the painter's own label purity (share of their images in their majority style) as the ceiling any
painter-level map could reach. -> results/an_memorization.csv"""
import sys; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from collections import Counter
import data, textbank, names, entities
rows = []
for ds in ('wikiart', 'mp100k'):
    X, Y, y, sp, A = data.pool(ds, 'ViT-B-32_openai'); B = textbank.load(ds, 'ViT-B-32_openai')
    idx = {k: i for i, k in enumerate(B['pkeys'])}
    M = B['pM'] / B['pM'].sum(1, keepdims=True)
    for a in sorted(set(A)):
        k = entities.key(a); i = idx.get(k)
        if i is None: continue
        lab = y[A == a]; c = Counter(lab); maj, cnt = c.most_common(1)[0]
        rows.append(dict(dataset=ds, artist=a, n=len(lab), purity=cnt / len(lab), maj=int(maj), llm_top=int(M[i].argmax()),
                         llm_mass_on_maj=float(M[i, maj]), img_share_llm_top=float((lab == M[i].argmax()).mean())))
r = pd.DataFrame(rows); r.to_csv('results/an_memorization.csv', index=False)
for ds, g in r.groupby('dataset'):
    w = g.n / g.n.sum()
    print(ds, 'painters', len(g), 'agreement(painter) %.1f%%' % (100 * (g.llm_top == g.maj).mean()),
          'agreement(image-weighted) %.1f%%' % (100 * (w * (g.llm_top == g.maj)).sum()),
          'mean LLM mass on dataset majority %.2f' % g.llm_mass_on_maj.mean(),
          'images labelled with LLM top style %.1f%%' % (100 * (w * g.img_share_llm_top).sum()),
          'purity ceiling %.1f%%' % (100 * (w * g.purity).sum()))
