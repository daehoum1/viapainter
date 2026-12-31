"""Validation-tuned TransCLIP and StatA (revision 1, R2 comments 6-7).
The submitted paper ran both with the authors' zero-shot constants. Here each receives an exhaustive validation search over 1,800
configurations, more than three times ViaPainter's 576, with the same selection rule (validation partition alone, then one run on
the test partition alone). The authors' constants are one point of each grid and come first, so ties resolve to them. The ranges
were fixed on validation partitions only (selections of a first 576-point grid were spread over its whole range).
  s    multiplier of the backbone's logit scale in the initial prediction   (default 1)
  lam  exponent of the initial prediction y_hat in the z-update             (default 1)
  lap  weight of the kNN Laplacian term                                     (default 1)
  k    neighbours of the affinity graph                                     (default 3)
  m    TransCLIP: confident samples per class for the mean initialisation   (default 8)
  a    StatA: anchor strength alpha                                         (default 1)
The updates are the authors' (third_party/), written as matrix products and batched over configurations; scripts/check_tta_grid.py
verifies that the default configuration reproduces transclip.py / stata.py."""
import itertools, numpy as np, torch
import transclip as TC

S_, LAM, LAP, K_ = (0.25, 0.5, 1.0, 2.0, 4.0), (0.125, 0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 1.0, 2.0, 4.0, 8.0), (3, 10, 20)
TC_DEFAULT, ST_DEFAULT = (1.0, 1.0, 1.0, 3, 8), (1.0, 1.0, 1.0, 3, 1.0)
def _grid(axes, d): g = list(itertools.product(*axes)); g.remove(d); return [d] + g
TC_GRID = _grid((S_, LAM, LAP, K_, (8, 32, 128, 256)), TC_DEFAULT)
ST_GRID = _grid((S_, LAM, LAP, K_, (0.01, 0.1, 1.0, 10.0)), ST_DEFAULT)
assert len(TC_GRID) == len(ST_GRID) == 1800
OUTER, INNER, CELLS = 10, 5, 4e7     # CELLS: images x classes x configurations held at once

def _t(x): return torch.as_tensor(x, device='cuda', dtype=torch.float32)

class Prep:
    """Per-subset tensors shared by all configurations. init: None -> backbone logits, else log-scores of a fused prediction.
    Features and means are centred on the subset mean: every (x - mu) is unchanged and the expanded squares stay accurate."""
    def __init__(self, X, clf, scale, init=None):
        Q = _t(X); self.Q = Q / Q.norm(dim=1, keepdim=True); self.T = _t(clf)
        self.L = scale * self.Q @ self.T.T if init is None else _t(init); self.W = {}
        self.c = self.Q.mean(0, keepdim=True); self.Qc = self.Q - self.c; self.Q2 = self.Qc ** 2; self.q2 = self.Q2.sum(0)
    def aff(self, k):
        if k not in self.W:
            W = TC._affinity(self.Q, k).coalesce(); self.W[k] = (W + W.t()).coalesce().to_sparse_csr()
        return self.W[k]

def solve(P, host, cfgs):
    """cfgs share k. Returns z of shape (images, configurations, classes)."""
    Q, Qc = P.Q, P.Qc; n, d = Q.shape; C = P.L.shape[1]; B = len(cfgs); A = P.aff(cfgs[0][3]); assert len({c[3] for c in cfgs}) == 1
    s, lam, lap, k, last = [_t([c[i] for c in cfgs]) for i in range(5)]
    w = (lap * 50 / (2 * k))[None, :, None].expand(1, B, C).reshape(1, B * C); nrm = lambda m: m / m.norm(dim=-1, keepdim=True)
    lg = torch.log_softmax(s[None, :, None] * P.L[:, None], 2); z = lg.exp(); yl = torch.exp(lam[None, :, None] * lg); del lg
    prod = lambda M: (Qc @ M.reshape(B * C, d).T)                                     # (n, BC)
    zt = lambda F: (z.reshape(n, B * C).T @ F).reshape(B, C, d)
    if host == 'TransCLIP':
        v, i = z.reshape(n, B * C).topk(int(min(last.max(), n)), dim=0); rank = torch.arange(len(v), device=v.device)[:, None]
        v = v * (rank < last[None, :, None].expand(1, B, C).reshape(1, B * C)); top = torch.zeros(n, B * C, device=v.device).scatter_(0, i, v)
        mu = nrm((top.T @ Q).reshape(B, C, d)); del top; var = torch.full((B, 1, d), 1 / d, device=Q.device)
    else:
        mu0 = P.T[None]; c0 = mu0 - P.c; nj = z.sum(0)[..., None]
        cov0 = ((P.q2[None] - 2 * (c0 * zt(Qc)).sum(1) + (nj * c0 ** 2).sum(1)) / n)[:, None]; mu = mu0.expand(B, C, d); var = cov0.expand(B, C, d)
    for it in range(OUTER + 1):
        mc = mu - P.c; l = prod(mc / var) - 0.5 * (mc ** 2 / var).sum(2).reshape(1, B * C)
        if host == 'StatA': l = l - 0.5 * (P.Q2 @ (1 / var).reshape(B * C, d).T) - 0.5 * var.log().sum(2).reshape(1, B * C)
        for _ in range(INNER):
            u = (l + w * (A @ z.reshape(n, B * C))).reshape(n, B, C)
            z = yl * torch.exp((u - u.amax(2, keepdim=True)) / 50); z = z / z.sum(2, keepdim=True)
        if it == OUTER: return z
        nj = z.sum(0)[..., None]; mu = nrm(zt(Q) / nj)
        if host == 'TransCLIP':
            mc = mu - P.c; var = ((P.q2[None] - 2 * (mc * zt(Qc)).sum(1) + (nj * mc ** 2).sum(1)) / nj.sum(1))[:, None]
        else:
            hard = torch.zeros(B, C, device=Q.device).scatter_add_(1, z.argmax(2).T, torch.ones(B, n, device=Q.device))
            b = (hard / (last[:, None] + hard + 1e-12))[..., None]
            mu = nrm(b * mu + (1 - b) * mu0); mc = mu - P.c
            var = b * ((zt(P.Q2) - 2 * mc * zt(Qc)) / nj + mc ** 2) + (1 - b) * (cov0 + (mu0 - mu) ** 2)

GRID = {'TransCLIP': TC_GRID, 'StatA': ST_GRID}
def run_one(P, host, cfg): return solve(P, host, [cfg])[:, 0]

def sweep(P, host, y, C):
    """validation (bAcc, Top-1) of every configuration; a configuration that produces non-finite scores is scored 0."""
    yy = torch.as_tensor(np.asarray(y), device='cuda').long(); O = torch.nn.functional.one_hot(yy, C).float(); cnt = O.sum(0); ok = cnt > 0
    grid = GRID[host]; out = np.zeros((len(grid), 2)); step = max(1, int(CELLS // (len(yy) * C)))
    for k in K_:
        ids = [i for i, c in enumerate(grid) if c[3] == k]
        for j in range(0, len(ids), step):
            part = ids[j:j + step]; z = solve(P, host, [grid[i] for i in part]); fin = torch.isfinite(z).all(2).all(0)
            hit = (z.argmax(2) == yy[:, None]).float(); rec = (O.T @ hit)[ok] / cnt[ok][:, None]
            out[part] = (torch.stack([rec.mean(0), hit.mean(0)], 1) * fin[:, None]).cpu().numpy()
    return out

def select(S, host, metric='bacc'):
    c = S[:, 0 if metric == 'bacc' else 1]; return GRID[host][int(np.flatnonzero(c >= c.max() - 1e-9)[0])]
