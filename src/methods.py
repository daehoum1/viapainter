"""Building blocks (GPU torch): kNN graph, label propagation, Sinkhorn balancing,
softmax-regression probe on pseudo-labels."""
import numpy as np, torch
dev = 'cuda'

def T(x): return torch.as_tensor(x, device=dev, dtype=torch.float32)

def knn_graph(X, k=10):
    """Symmetric, degree-normalised kNN affinity (sparse COO on GPU), cosine weights clipped >=0."""
    X = T(X); X = X / X.norm(dim=1, keepdim=True); N = len(X)
    vals, idx = [], []
    for s in range(0, N, 8192):
        S = X[s:s + 8192] @ X.T
        S[torch.arange(S.shape[0]), torch.arange(s, s + S.shape[0])] = -2
        v, i = S.topk(k, dim=1); vals.append(v.clamp(min=0)); idx.append(i)
    v = torch.cat(vals); i = torch.cat(idx)
    rows = torch.arange(N, device=dev).repeat_interleave(k)
    W = torch.sparse_coo_tensor(torch.stack([rows, i.flatten()]), v.flatten(), (N, N))
    W = (W + W.t()).coalesce()
    d = torch.sparse.sum(W, 1).to_dense().clamp(min=1e-8) ** -0.5
    ii = W.indices(); w = W.values() * d[ii[0]] * d[ii[1]]
    return torch.sparse_coo_tensor(ii, w, (N, N)).coalesce()

def propagate(W, Y0, alpha=0.9, iters=20):
    """F = (1-a) sum a^t W^t Y0 (Zhou et al.) by fixed-point iterations; returns row-normalised."""
    Y0 = T(Y0); F = Y0.clone()
    for _ in range(iters): F = alpha * torch.sparse.mm(W, F) + (1 - alpha) * Y0
    return F / F.sum(1, keepdim=True).clamp(min=1e-12)

def sinkhorn(P, iters=30, prior=None):
    P = T(P).double().clamp(min=1e-30); C = P.shape[1]
    r = torch.full((C,), 1.0 / C, device=dev, dtype=torch.double) if prior is None else T(prior).double()
    for _ in range(iters):
        P = P * (r / P.mean(0))[None]; P = P / P.sum(1, keepdim=True)
    return P.float()

def softmax_probe(X, targets, weights=None, l2=1e-3, steps=300, W0=None, lr=0.5):
    """Multinomial logistic regression (bias-free logits = s * x W) on soft targets, LBFGS."""
    X = T(X); Tt = T(targets); N, D = X.shape; C = Tt.shape[1]
    w = torch.ones(N, device=dev) if weights is None else T(weights)
    Wm = (T(W0).clone() if W0 is not None else torch.zeros(D, C, device=dev)).requires_grad_(True)
    b = torch.zeros(C, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([Wm, b], lr=lr, max_iter=steps, history_size=20, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        lp = torch.log_softmax(X @ Wm + b, 1)
        loss = -(w[:, None] * Tt * lp).sum() / w.sum() + l2 * (Wm ** 2).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad(): return torch.softmax(X @ Wm + b, 1)

def select_balanced(P, per_class):
    """Top-`per_class` most confident images per predicted class -> index, hard label."""
    P = T(P); conf, lab = P.max(1); idx = []
    for c in range(P.shape[1]):
        m = torch.where(lab == c)[0]
        idx.append(m[conf[m].argsort(descending=True)[:per_class]])
    idx = torch.cat(idx); return idx, lab[idx]

def bacc_t(y, pred, C):
    y = T(y).long(); pred = pred.long()
    rec = torch.stack([(pred[y == c] == c).float().mean() for c in range(C) if bool((y == c).any())])  # classes present
    return float(rec.mean()), float((pred == y).float().mean())
