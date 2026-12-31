"""kbdist: union-KB painters with LLM-estimated style distributions as the painter->style map.
Painters the LLM marks as fully 'other' (unknown / off-list) keep their list-membership row."""
import sys, json; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np
from lab import *
for ds in DATASETS:
    cls = Pool(ds, TAGS[0]).class_names; dist = json.load(open(f'assets/artist_dist_{ds}_d0+d1+d2.json'))['dist']
    for tg in TAGS:
        kb = np.load(f'cache/kb_{ds}_d0+d1+d2_{tg}.npz', allow_pickle=True); names = list(kb['names']); Mc = kb['M'].astype(float)
        Md = np.zeros_like(Mc); miss = 0
        for i, n in enumerate(names):
            r = dist.get(n)
            if isinstance(r, dict):
                for s, p in r.items():
                    if s in cls:
                        try: Md[i, cls.index(s)] = float(p)
                        except (TypeError, ValueError): pass
            if Md[i].sum() < 1e-6: Md[i] = Mc[i] / Mc[i].sum(); miss += 1
        np.savez(f'cache/kbdist_{ds}_U_{tg}.npz', E=kb['E'], M=Md, names=kb['names'])
        Mm = 0.5 * Md / Md.sum(1, keepdims=True) + 0.5 * Mc / Mc.sum(1, keepdims=True)
        np.savez(f'cache/kbmix_{ds}_U_{tg}.npz', E=kb['E'], M=Mm, names=kb['names'])
    print(ds, 'fallback rows', miss, 'of', len(names))
