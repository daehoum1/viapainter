"""Every compared method behind one interface.

A method is (grid, fn): fn(ctx, cfg) -> [n, C] class scores for the images of ONE subset.
ctx = Ctx(X, Y, bank, seed) holds that subset only; graphs, kNN caches and incidence
matrices are built lazily per subset and cached on ctx.

Protocol (identical for every method): each method is run on the validation subset for
every grid config, the best config is chosen on validation bAcc (or Top-1), and that
config is then run on the test subset alone. So transductive methods only ever see
the images they are scored on.
"""
from __future__ import annotations
import itertools, sys
import numpy as np, torch

sys.path.insert(0, './external/ugsp'); sys.path.insert(0, './external/hyper/src'); sys.path.insert(0, './external/hyper2_analysis')
from ugsp.graph import build_knn_graph
from ugsp.propagation import score_propagation
from concept_hypergraph import build_incidence_matrix, build_combined_propagation_matrix, uchsp_propagate
from zlap_impl import precompute_knn, zlap_transductive
import pipeline
from pipeline import Runner
LAST_PRED = None


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


class Ctx:
    def __init__(self, X, Y, bank, seed):
        self.X = X / np.linalg.norm(X, axis=1, keepdims=True); self.Y = Y; self.B = bank; self.seed = seed
        self.C = Y.shape[1]; self._c = {}

    def get(self, key, fn):
        if key not in self._c: self._c[key] = fn()
        return self._c[key]

    def cos(self, E): return self.X @ E.T

    def owner_mean(self, E, owner):
        S = self.cos(E); return np.stack([S[:, owner == c].mean(1) for c in range(self.C)], 1)


# ---------- inductive (per-image) baselines ----------
def vanilla(ctx, cfg): return ctx.Y

def dclip(ctx, cfg): return softmax(ctx.B['scale'] * ctx.owner_mean(ctx.B['dclip'], ctx.B['dclip_owner']))

def _cupl_e(B):
    """CuPL + e (Pratt et al. 2023): CuPL sentences ensembled with the hand-written templates."""
    E = B['cupl'] + B['clf']; return E / np.linalg.norm(E, axis=1, keepdims=True)

def cupl(ctx, cfg): return softmax(ctx.B['scale'] * ctx.cos(_cupl_e(ctx.B)))

def waffle(ctx, cfg):
    s = ctx.seed if f'waffle_{ctx.seed}' in ctx.B else 42
    return softmax(ctx.B['scale'] * ctx.owner_mean(ctx.B[f'waffle_{s}'], ctx.B[f'waffle_{s}_owner']))

def chils(ctx, cfg):
    """CHiLS (Novack et al. 2023), superclass-reweighted variant: p(sub) * p(parent), predict parent of argmax."""
    own = ctx.B['chils_owner']; psub = softmax(ctx.B['scale'] * ctx.cos(ctx.B['chils']))
    rw = psub * ctx.Y[:, own]
    out = np.stack([rw[:, own == c].max(1) for c in range(ctx.C)], 1)
    return out / out.sum(1, keepdims=True)


# ---------- transductive baselines ----------
SP_GRID = list(itertools.product([1, 2, 3], [0.1, 0.3, 0.5, 0.7, 0.9]))

def knn_sp(ctx, cfg):
    W = ctx.get('W10', lambda: build_knn_graph(ctx.X, k=10, metric='cosine'))
    return score_propagation(W, ctx.Y, K=cfg[0], alpha=cfg[1])

ZLAP_GRID = list(itertools.product([5, 10, 20, 40, 80], [1.0, 3.0, 5.0], [0.3, 0.5, 0.7, 0.9, 0.95]))

def _zlap(ctx, cfg, clf, key, cross=None):
    kc = ctx.get(('zknn', key), lambda: precompute_knn(ctx.X, clf, 80))
    return zlap_transductive(ctx.X, clf, *cfg, knn_cache=kc, cross_affinity=cross)

def zlap(ctx, cfg): return _zlap(ctx, cfg, ctx.B['clf'], 'clf')

def cupl_zlap(ctx, cfg): return _zlap(ctx, cfg, _cupl_e(ctx.B), 'cupl')

def dclip_zlap(ctx, cfg):
    S = ctx.get('dclipS', lambda: ctx.owner_mean(ctx.B['dclip'], ctx.B['dclip_owner']))
    return _zlap(ctx, cfg, ctx.B['clf'], 'clf', cross=S)

CGPR_GRID = list(itertools.product([50, 100, 200, 300, 500], [False, True], [0.1, 0.3, 0.5, 0.7, 0.9], [1, 2], [0.5, 1.0, 2.0, 4.0]))

def cgpr(ctx, cfg):
    """CGPR's reported configuration 'kNN + Concept Hypergraph + Uncertainty' (hyper/src/concept_hypergraph.py)."""
    top_r, norm, alpha, steps, beta = cfg
    W = ctx.get('W10', lambda: build_knn_graph(ctx.X, k=10, metric='cosine'))
    Bm = ctx.get(('inc', top_r, norm), lambda: build_incidence_matrix(ctx.X, ctx.B['cgpr'], top_r=min(top_r, len(ctx.X)), normalize=norm))
    P = ctx.get(('P', top_r, norm, alpha), lambda: build_combined_propagation_matrix(W, Bm, alpha=alpha))
    return uchsp_propagate(P, ctx.Y, steps=steps, beta=beta)['scores']


def transclip(ctx, cfg):
    from transclip import transclip_zs
    return transclip_zs(ctx.X, ctx.B['clf'], float(ctx.B['scale']))


def stata(ctx, cfg):
    from stata import stata_zs
    return stata_zs(ctx.X, ctx.B['clf'], float(ctx.B['scale']))


# ---------- ours ----------
def _runner(ctx, E_key='pE', mask=None, M=None, EM=None, key=None):
    """EM=(E, M) overrides the bank's painter KB (KB-variant ablations); key must then name the variant."""
    def mk():
        if EM is not None: E, Mm = EM
        else: E = ctx.B[E_key]; Mm = ctx.B['pM'] if M is None else M
        if mask is not None: E, Mm = E[mask], Mm[mask]
        return Runner(ctx.X, ctx.Y, E, Mm)
    return ctx.get(('runner', E_key, key, None if mask is None else hash(mask.tobytes()), None if M is None else hash(np.asarray(M).tobytes())), mk)

PROBES = pipeline.PROBE   # (0,): no self-training (revision 1)
OURS_GRID = [c + (pc,) for c in itertools.product(*pipeline.GRID_V2.values()) if not (c[1] == 0 and c[0] != pipeline.GRID_V2['tau'][0])
             for pc in PROBES]
IND_GRID = [(tau, lam, 0.0, 0, 0) for tau in pipeline.GRID_V2['tau'] for lam in pipeline.GRID_V2['lam'] if not (lam == 0 and tau != pipeline.GRID_V2['tau'][0])]

def ours(ctx, cfg, **kw):
    return _runner(ctx, **kw).scores(*cfg).cpu().numpy()

def ours_stata(ctx, cfg, **kw):
    """Painter evidence (inductive fusion, cfg=(tau, lam)) used as StatA's initial prediction y_hat."""
    from stata import stata_zs
    S = _runner(ctx, **kw).scores(cfg[0], cfg[1], 0.0, 0, 0).cpu().numpy()
    return stata_zs(ctx.X, ctx.B['clf'], float(ctx.B['scale']), init_probs=S)

def ours_transclip(ctx, cfg, **kw):
    """Painter evidence (inductive fusion, cfg=(tau, lam)) used as TransCLIP's initial prediction."""
    from transclip import transclip_zs
    S = _runner(ctx, **kw).scores(cfg[0], cfg[1], 0.0, 0, 0).cpu().numpy()
    return transclip_zs(ctx.X, ctx.B['clf'], float(ctx.B['scale']), init_logits=np.log(S + 1e-9))


METHODS = {
    'Vanilla': ([None], vanilla),
    'DCLIP': ([None], dclip),
    'CuPL': ([None], cupl),
    'WaffleCLIP': ([None], waffle),
    'CHiLS': ([None], chils),
    'Ours (inductive)': (IND_GRID, ours),
    'kNN-SP': (SP_GRID, knn_sp),
    'ZLaP': (ZLAP_GRID, zlap),
    'DCLIP+ZLaP': (ZLAP_GRID, dclip_zlap),
    'CuPL+ZLaP': (ZLAP_GRID, cupl_zlap),
    'CGPR': (CGPR_GRID, cgpr),
    'TransCLIP': ([None], transclip),
    'StatA': ([None], stata),
    'Ours-KB+StatA': ([c[:2] for c in IND_GRID], ours_stata),
    'Ours-KB+TransCLIP': ([c[:2] for c in IND_GRID], ours_transclip),
    'Ours': (OURS_GRID, ours),
}


def bacc_top1(S, y, C):
    p = np.asarray(S).argmax(1)
    rec = [(p[y == c] == c).mean() for c in range(C) if (y == c).any()]
    return float(np.mean(rec)), float((p == y).mean())


def select_and_test(name, ctxV, yV, ctxT, yT, fn=None, grid=None, metric='bacc', **kw):
    """Return (cfg, test bAcc, test Top-1). Ties keep the earlier (simpler) config."""
    g, f = METHODS[name] if fn is None else (grid, fn)
    mi = 0 if metric == 'bacc' else 1
    best, bcfg = -1.0, g[0]
    if len(g) > 1:
        for cfg in g:
            s = bacc_top1(f(ctxV, cfg, **kw), yV, ctxV.C)[mi]
            if s > best + 1e-12: best, bcfg = s, cfg
    St = f(ctxT, bcfg, **kw); b, t = bacc_top1(St, yT, ctxT.C)
    global LAST_PRED; LAST_PRED = np.asarray(St).argmax(1)
    return bcfg, b, t


def ours_select(ctxV, yV, ctxT, yT, metric='bacc', grid=None, probe=PROBES, **kw):
    """Our method's selection is staged exactly as in Runner.select: (tau, lam, alpha, balance) exhaustively on
    validation, then the pseudo-label probe size. `grid` restricts the stage-1 grid (ablations)."""
    import torch
    g = dict(pipeline.GRID_V2) if grid is None else grid
    saved_g, saved_p = dict(pipeline.GRID), pipeline.PROBE
    pipeline.GRID.clear(); pipeline.GRID.update(g); pipeline.PROBE = probe
    try:
        RV = _runner(ctxV, **kw); cfg = RV.select(torch.as_tensor(yV, device='cuda'), np.arange(len(yV)), 0 if metric == 'bacc' else 1)
    finally:
        pipeline.GRID.clear(); pipeline.GRID.update(saved_g); pipeline.PROBE = saved_p
    St = ours(ctxT, cfg, **kw); b, t = bacc_top1(St, yT, ctxT.C)
    global LAST_PRED; LAST_PRED = np.asarray(St).argmax(1)
    return tuple(cfg), b, t


def run(name, cV, yV, cT, yT, metric='bacc', **kw):
    """Dispatch used by every experiment script."""
    if name == 'Ours': return ours_select(cV, yV, cT, yT, metric, **kw)
    if name == 'Ours (inductive)':
        g = dict(pipeline.GRID_V2, alpha=(0.0,), sk=(0,)); return ours_select(cV, yV, cT, yT, metric, grid=g, probe=(0,), **kw)
    if name.startswith('Ours'): return select_and_test(name, cV, yV, cT, yT, metric=metric, **kw)
    return select_and_test(name, cV, yV, cT, yT, metric=metric)


def plug_select(host, cV, yV, cT, yT, metric='bacc', **kw):
    """Painter evidence plugged into another transductive method: (tau, lam) chosen first as for the inductive
    variant, then the host's own grid on top of the fused scores. host in {'kNN-SP', 'ZLaP'}."""
    import torch
    mi = 0 if metric == 'bacc' else 1
    g = dict(pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
    ind_cfg, _, _ = ours_select(cV, yV, cT, yT, metric, grid=g, probe=(0,), **kw)
    def fused(ctx): return _runner(ctx, **kw).scores(ind_cfg[0], ind_cfg[1], 0.0, 0, 0).cpu().numpy()
    if host == 'kNN-SP':
        grid = SP_GRID
        def f(ctx, cfg):
            W = ctx.get('W10', lambda: build_knn_graph(ctx.X, k=10, metric='cosine'))
            return score_propagation(W, ctx.get(('fused', ind_cfg), lambda: fused(ctx)), K=cfg[0], alpha=cfg[1])
    else:
        grid = ZLAP_GRID
        def f(ctx, cfg):
            Fs = ctx.get(('fused', ind_cfg), lambda: fused(ctx))
            return _zlap(ctx, cfg, ctx.B['clf'], 'clf', cross=Fs)
    cfg, b, t = select_and_test(None, cV, yV, cT, yT, fn=f, grid=grid, metric=metric)
    return (tuple(ind_cfg[:2]), cfg), b, t

_run0 = run
def run(name, cV, yV, cT, yT, metric='bacc', **kw):
    if name in ('Ours-KB+kNN-SP', 'Ours-KB+ZLaP'): return plug_select(name.split('+')[1], cV, yV, cT, yT, metric, **kw)
    return _run0(name, cV, yV, cT, yT, metric, **kw)

NOLABEL_CFG = (0.01, 0.7, 0.5, 2, 0)   # fixed a priori (Section III-F); identical to exp_ablation.DEFAULT
_run1 = run
def run(name, cV, yV, cT, yT, metric='bacc', **kw):
    """'Ours (no labels)': the fixed label-free configuration, applied to the test partition alone (validation unused)."""
    if name == 'Ours (no labels)':
        global LAST_PRED
        St = ours(cT, NOLABEL_CFG, **kw); b, t = bacc_top1(St, yT, cT.C); LAST_PRED = np.asarray(St).argmax(1)
        return NOLABEL_CFG, b, t
    return _run1(name, cV, yV, cT, yT, metric, **kw)


import os
if os.environ.get('TTA_GRID'):
    """Revision 1 (R2-6/7): TransCLIP and StatA, alone and with the painter evidence, tuned on the validation partition over the
    1,800-configuration grids of tta_grid.py. With painters, (tau, lam) is chosen first as for the inductive variant and the
    host's own grid is searched on top, exactly as plug_select does for kNN-SP and ZLaP."""
    import tta_grid as _G
    _run2 = run
    def run(name, cV, yV, cT, yT, metric='bacc', **kw):
        host = name.split('+')[-1]
        if host not in _G.GRID or name not in (host, 'Ours-KB+' + host): return _run2(name, cV, yV, cT, yT, metric, **kw)
        global LAST_PRED
        if name == host:
            ind = None; mk = lambda c: c.get(('ttaP',), lambda: _G.Prep(c.X, c.B['clf'], float(c.B['scale'])))
        else:
            ind, _, _ = ours_select(cV, yV, cT, yT, metric, grid=dict(pipeline.GRID_V2, alpha=(0.0,), sk=(0,)), probe=(0,), **kw); ind = tuple(ind[:2])
            mk = lambda c: c.get(('ttaP', ind), lambda: _G.Prep(c.X, c.B['clf'], float(c.B['scale']), init=np.log(_runner(c, **kw).scores(*ind, 0.0, 0, 0).cpu().numpy() + 1e-9)))
        S = cV.get(('ttaS', host, ind), lambda: _G.sweep(mk(cV), host, yV, cV.C)); cfg = _G.select(S, host, metric)
        z = _G.run_one(mk(cT), host, cfg).cpu().numpy(); b, t = bacc_top1(z, yT, cT.C); LAST_PRED = z.argmax(1)
        return (cfg if ind is None else (ind, cfg)), b, t
