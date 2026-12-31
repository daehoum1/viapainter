"""Zero-shot TransCLIP (Zanella et al., NeurIPS 2024), ported from the authors' release
github.com/MaxZanella/transduction-for-vlms (TransCLIP_solver/*.py): identical updates, constants
(lambda=1, 10 outer iterations, 5 z-iterations, 3 neighbours, 8 confident samples per class for mu init,
std init 1/d). Only change: the kNN affinity is computed in GPU chunks instead of a dense N x N matrix.
initial logits = logit_scale * x.clf (the reference hard-codes 100, which is CLIP's scale)."""
import sys, torch
sys.path.insert(0, './third_party/transclip')
from TransCLIP_solver.TransCLIP_utils import update_z, update_mu, update_sigma, init_z, init_mu, init_sigma, Gaussian

def _affinity(Q, k=3, chunk=4096):
    N = Q.shape[0]; rows, cols, vals = [], [], []
    for s in range(0, N, chunk):
        S = Q[s:s + chunk] @ Q.T
        v, i = S.topk(k + 1, dim=1); v, i = v[:, 1:], i[:, 1:]
        rows.append(torch.arange(s, s + S.shape[0], device=Q.device).repeat_interleave(k)); cols.append(i.flatten()); vals.append(v.flatten())
    return torch.sparse_coo_tensor(torch.stack([torch.cat(rows), torch.cat(cols)]), torch.cat(vals), (N, N))

def transclip_zs(X, clf, scale, init_logits=None):
    Q = torch.as_tensor(X, device='cuda', dtype=torch.float32); Q = Q / Q.norm(dim=1, keepdim=True)
    T = torch.as_tensor(clf, device='cuda', dtype=torch.float32)
    logits = scale * Q @ T.T if init_logits is None else torch.as_tensor(init_logits, device='cuda', dtype=torch.float32)
    K, d, n = T.shape[0], Q.shape[1], Q.shape[0]
    y_hat, z = init_z(logits, softmax=True)
    mu = init_mu(K, d, z, Q, None, None); adapter = Gaussian(mu=mu, std=init_sigma(d, 1 / d)).cuda()
    W = _affinity(Q, 3)
    for k in range(11):
        g = adapter(Q, no_exp=True)
        z = update_z(g, y_hat, z, W, 1, 3, None)[0:n]
        if k == 10: break
        adapter = update_mu(adapter, 0, Q, z, None, None); adapter = update_sigma(adapter, 0, Q, z, None, None)
    return z.cpu().numpy()
