import numpy as np, torch
def kmeans(X, K, iters=30, seed=0):
    """Spherical k-means on GPU; returns assignments."""
    g = torch.Generator(device='cuda').manual_seed(seed)
    X = torch.tensor(X, device='cuda', dtype=torch.float32); X = X / X.norm(dim=1, keepdim=True)
    Cn = X[torch.randperm(len(X), generator=g, device='cuda')[:K]].clone()
    for _ in range(iters):
        a = (X @ Cn.T).argmax(1)
        Cn = torch.zeros_like(Cn).index_add_(0, a, X)
        empty = Cn.norm(dim=1) < 1e-8
        Cn[empty] = X[torch.randint(len(X), (int(empty.sum()),), generator=g, device='cuda')]
        Cn = Cn / Cn.norm(dim=1, keepdim=True)
    return (X @ Cn.T).argmax(1).cpu().numpy()
