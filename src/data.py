"""Uniform access to every image set used in the paper.
pool(ds, tag)    -> X, Y, labels, splits{seed:(val,test)}, artists   (artist-disjoint pooled val+test)
heldout(ds, tag) -> X, Y, labels, artists                              (the ORIGINAL TRAIN split, never used in development)
tags: the 4 base backbones (r4 cache / CAPR train cache) and the large ones (cache/large_*, cache/heldout_large_*)."""
import numpy as np, sys
sys.path.insert(0, './src')
from lab import Pool, TAGS
ROOT = '.'
CAPR_TRAIN = './cache/train_cache'
IMG_ROOT = {'wikiart': './datasets/wikiart', 'mp100k': './datasets/multitask_painting/images'}
_P = {}
def _base(ds):
    if ds not in _P: _P[ds] = Pool(ds, TAGS[0])
    return _P[ds]
def pool(ds, tag):
    P0 = _base(ds)
    if tag in TAGS:
        P = Pool(ds, tag); X, Y = P.X, P.Y
    else:
        z = np.load(f'{ROOT}/cache/large_{ds}_{tag}.npz'); X, Y = z['X'], z['Y']
    return X, Y, P0.labels, P0.splits, P0.artists()
def heldout(ds, tag):
    f = f'{CAPR_TRAIN}/{ds}/{tag}.npz' if tag in TAGS else f'{ROOT}/cache/heldout_large_{ds}_{tag}.npz'
    z = np.load(f, allow_pickle=True); X = z['image_embs'] if 'image_embs' in z.files else z['X']
    meta = np.load(f'{CAPR_TRAIN}/{ds}/{TAGS[0]}.npz', allow_pickle=True)
    return X, z['Y'], meta['labels'], np.array([str(a) for a in meta['artists']]), meta['filenames']

def image_level_splits(labels, seeds=(42, 43, 44, 45, 46), val_frac=0.2):
    """CGPR's original (published) protocol: class-stratified IMAGE-level 20/80 resplit (hyper2 cgpr_lab.Pool.split)."""
    out = {}
    for seed in seeds:
        rng = np.random.default_rng(seed); vi, ti = [], []
        for c in np.unique(labels):
            ci = rng.permutation(np.where(labels == c)[0]); n = max(1, int(round(len(ci) * val_frac)))
            vi.extend(ci[:n].tolist()); ti.extend(ci[n:].tolist())
        out[seed] = (np.array(vi), np.array(ti))
    return out
