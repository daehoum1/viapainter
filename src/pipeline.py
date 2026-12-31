"""Candidate method: painter-mediated evidence + transductive refinement, val-selected per seed."""
import itertools, numpy as np, torch
import torch.nn.functional as Fn
from methods import T, knn_graph, propagate, sinkhorn, select_balanced, bacc_t, dev

def fuse(Yv, Pa, lam):
    return torch.softmax((1 - lam) * torch.log(Yv + 1e-9) + lam * torch.log(Pa + 1e-6), 1)

def painter_evidence(X, Ea, M, tau):
    M = M / M.sum(1, keepdim=True)
    return torch.softmax(X @ Ea.T / tau, 1) @ M

def probe(X, S, per_class, C, l2=1e-4):
    idx, lab = select_balanced(S, per_class)
    Wm = torch.zeros(X.shape[1], C, device=dev, requires_grad=True); b = torch.zeros(C, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([Wm, b], lr=1.0, max_iter=60, history_size=10)
    def cl():
        opt.zero_grad(); l = Fn.cross_entropy(X[idx] @ Wm + b, lab) + l2 * (Wm ** 2).sum(); l.backward(); return l
    opt.step(cl)
    with torch.no_grad(): return torch.softmax(X @ Wm + b, 1)

def blend_prior(P, iters=20):
    """Prior-aware Sinkhorn target r ~ sqrt(u * fbar), fbar = mean prediction (the class marginal of the row-normalized scores).
    (Earlier written as a Saerens-EM loop with fbar as both source prior and start; that loop is at its fixed point from the
    first step, so this closed form is numerically identical; `iters` is kept for call compatibility and unused.)"""
    P = T(P); P = P / P.sum(1, keepdim=True); pri = P.mean(0)
    pri = (pri / P.shape[1]) ** 0.5
    return (pri / pri.sum()).cpu().numpy()

GRID = dict(tau=(0.005, 0.01, 0.02), lam=(0.0, 0.3, 0.5, 0.7, 0.85, 1.0), alpha=(0.0, 0.3, 0.5, 0.7), sk=(0, 1))
GRID_V2 = dict(GRID, sk=(0, 1, 2))  # 2 = Sinkhorn to sqrt(uniform x EM-estimated prior)
import os
if os.environ.get('PIPELINE_V2'): GRID.update(GRID_V2)
PROBE = (0,)   # revision 1: the class-balanced self-training step is no longer part of ViaPainter; (0, 200, 400) restores it (ablation row)

class Runner:
    def __init__(self, X, Yv, Ea, M, k=10):
        self.X, self.Yv, self.Ea, self.M = T(X), T(Yv), T(Ea), T(M)
        self.W = knn_graph(X, k); self.C = self.Yv.shape[1]; self.cache = {}
    def scores(self, tau, lam, alpha, sk, pc=0):
        key = (tau, lam)
        if key not in self.cache:
            self.cache[key] = fuse(self.Yv, painter_evidence(self.X, self.Ea, self.M, tau), lam) if lam > 0 else self.Yv
        S = self.cache[key]
        if alpha > 0: S = propagate(self.W, S, alpha)
        if sk == 1: S = sinkhorn(S)
        elif sk == 2: S = sinkhorn(S, prior=blend_prior(S))
        if pc:
            k = ('probe', tau, lam, alpha, sk, pc)
            if k not in self.cache: self.cache[k] = torch.softmax(torch.log(probe(self.X, S, pc, self.C) + 1e-9) + torch.log(S + 1e-9), 1)
            S = self.cache[k]
        return S
    def select(self, y, v, metric=0):
        """Staged val selection: (tau, lam, alpha, sk) exhaustively, then probe size. metric 0=bAcc."""
        best, vl = (-1, None), v.tolist()
        for tau, lam, alpha, sk in itertools.product(*GRID.values()):
            if lam == 0 and tau != GRID['tau'][0]: continue
            s = bacc_t(y[v], self.scores(tau, lam, alpha, sk).argmax(1)[vl], self.C)[metric]
            if s > best[0] + 1e-9: best = (s, (tau, lam, alpha, sk, 0))
        cfg = best[1]
        for pc in PROBE[1:]:
            s = bacc_t(y[v], self.scores(*cfg[:4], pc).argmax(1)[vl], self.C)[metric]
            if s > best[0] + 1e-9: best = (s, cfg[:4] + (pc,))
        return best[1]
