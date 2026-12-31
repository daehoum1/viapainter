"""StatA (Zanella et al., CVPR 2025), zero-shot transductive solver ported from the authors' release
github.com/MaxZanella/StatA (solvers/StatA.py, vendored in third_party/stata, AGPL-3.0) with its default constants
(alpha=1, hard beta, lambda_y_hat=1, lambda_laplacian=1, 3 neighbours, 10 iterations). Changes: (i) init_cov divides once
(see below); (ii) initial logits use the
backbone's logit scale (the release hard-codes CLIP's 100) and the kNN affinity is computed in GPU chunks."""
import sys, torch, torch.nn.functional as F
import importlib.util
_sp = importlib.util.spec_from_file_location('stata_ref', './third_party/stata/solvers/StatA.py')
_m = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(_m)
Gaussian, update_z, update_mu, update_cov, update_beta = _m.Gaussian, _m.update_z, _m.update_mu, _m.update_cov, _m.update_beta

def init_cov(clip_prototypes, query_features, z, chunk_size=2500):
    """Same quantity as the release's init_cov, sum_i sum_c z_ic (x_i - mu_c)^2 / n, with the division by n done ONCE.
    In the release the division sits inside the chunk loop, which is harmless for its test batches (< 2,500 samples) but
    divides the covariance once per 2,500-sample chunk on larger test sets, collapsing all predictions to one class."""
    n_query = z.size(0); cov = 0
    for s in range(0, n_query, chunk_size):
        e = min(s + chunk_size, n_query)
        cov = cov + torch.einsum('ij,ijk->k', z[s:e, :], (query_features[s:e][:, None, :] - clip_prototypes[None, :, 0, :]) ** 2)
    return cov / n_query
from transclip import _affinity

def stata_zs(X, clf, scale, alpha=1.0, max_iter=10, init_probs=None):
    Q = torch.as_tensor(X, device='cuda', dtype=torch.float32); Q = Q / Q.norm(dim=1, keepdim=True)
    P = torch.as_tensor(clf, device='cuda', dtype=torch.float32).T[None]      # (1, D, C) as in the release
    y_hat = F.softmax(scale * (Q @ P).squeeze(0), dim=1) if init_probs is None else torch.as_tensor(init_probs, device='cuda', dtype=torch.float32)
    z = y_hat.clone()
    mu = P.permute(2, 0, 1); cov = init_cov(P.permute(2, 0, 1), Q, z).unsqueeze(0).repeat(y_hat.size(-1), 1); init_covariance = cov
    adapter = Gaussian(mu=mu, cov=cov).cuda(); W = _affinity(Q, 3)
    for k in range(max_iter + 1):
        lk = adapter(Q, no_exp=True)
        z = update_z(lk, y_hat, z, W, 1, 1, 3, adapter.cov)
        if k == max_iter: break
        beta = update_beta(z, alpha, soft=False)
        adapter.set_mu(update_mu(adapter, Q, z, beta, P.permute(2, 0, 1)))
        adapter.set_cov(update_cov(adapter, Q, z, beta, P.permute(2, 0, 1), init_covariance))
    return z.cpu().numpy()
