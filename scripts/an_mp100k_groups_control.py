"""Revision 1 (R2-5): is the smaller gain on the 91 painters outside the inspected partitions a painter-overlap effect or a matter of
which painters these are? Reference distribution: 1,000 groups of 91 INSPECTED painters drawn at random, each matched to the 91 on the
painter's main class and image count (nearest in log count among 8 candidates), scored with the same saved predictions."""
import sys; sys.argv = ['x', 'none']; sys.path.insert(0, 'src'); sys.path.insert(0, './external/hyper2_analysis')
import numpy as np, pandas as pd, data
from lab import TAGS, SEEDS, SHORT
_, _, _, sp, ap = data.pool('mp100k', TAGS[0]); ap = np.asarray(ap).astype(str); insp = set(ap[sp[42][1]]) | set(ap[sp[43][1]])
_, _, y, A, _ = data.heldout('mp100k', TAGS[0]); A = np.asarray(A).astype(str); y = np.asarray(y); u, pid = np.unique(A, return_inverse=True); C = 20
cnt = np.zeros((len(u), C)); np.add.at(cnt, (pid, y), 1); main, size = cnt.argmax(1), cnt.sum(1); new = np.array([p not in insp for p in u]); G = np.flatnonzero(new); I = np.flatnonzero(~new)
print('images per painter: not inspected median %.0f max %d | inspected median %.0f max %d' % (np.median(size[G]), size[G].max(), np.median(size[I]), size[I].max()))
print('largest not-inspected painters:', [(u[g], int(size[g])) for g in G[np.argsort(-size[G])][:8]], '| share of the 5 largest %.2f' % (np.sort(size[G])[-5:].sum() / size[G].sum()))
nt = [sum(u[g] in set(ap[sp[s][1]]) for s in SEEDS) for g in G]; print('times in a pooled test partition (of 5):', np.bincount(nt).tolist())
rng = np.random.default_rng(0); groups = []
cand = {g: (lambda c: c[np.argsort(np.abs(np.log(size[c]) - np.log(size[g])))][:8])(I[main[I] == main[g]]) for g in G}
for _ in range(1000):
    used = set(); 
    for g in G[rng.permutation(len(G))]:
        c = [x for x in cand[g] if x not in used] or list(cand[g]); used.add(int(rng.choice(c)))
    groups.append(np.array(sorted(used)))
M = np.zeros((1001, len(u))); M[0, G] = 1
for i, g in enumerate(groups): M[i + 1, g] = 1
print('matched groups: images mean %.0f (target %d)' % ((M[1:] @ size).mean(), size[G].sum())); avg = {}
for tag in TAGS:
    z = np.load(f'results/exp_boot_ext/pred/confirm-mp100k_{tag}.npz'); B = {}
    for m in ('Ours', 'CGPR', 'CuPL+ZLaP'):
        r = []
        for s in SEEDS:
            t = z[f'{s}|idx']; h = np.zeros((len(u), C)); n = np.zeros_like(h); np.add.at(n, (pid[t], y[t]), 1); np.add.at(h, (pid[t], y[t]), z[f'{s}|{m}'] == y[t])
            with np.errstate(all='ignore'): r.append(np.nanmean((M @ h) / np.where(M @ n > 0, M @ n, np.nan), 1))
        B[m] = 100 * np.mean(r, 0)
    for m in ('CGPR', 'CuPL+ZLaP'):
        d = B['Ours'] - B[m]; avg.setdefault(m, []).append(d); q = np.percentile(d[1:], [2.5, 50, 97.5])
        print(f'{SHORT[tag]:9s} vs {m:10s} not-inspected {d[0]:5.1f} | matched inspected groups median {q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}] | share of matched groups at or below: {(d[1:] <= d[0]).mean():.3f}')
import json; J = {m: dict(gain=float(np.mean(d, 0)[0]), at_or_below=float((np.mean(d, 0)[1:] <= np.mean(d, 0)[0]).mean()), median=float(np.median(np.mean(d, 0)[1:]))) for m, d in avg.items()}; json.dump(J, open('results/an_mp100k_groups_control.json', 'w'), indent=1)
for m, d in avg.items():
    d = np.mean(d, 0); q = np.percentile(d[1:], [2.5, 50, 97.5]); print(f'4-backbone mean vs {m:10s} {d[0]:.1f} | matched median {q[1]:.1f} [{q[0]:.1f}, {q[2]:.1f}] | at or below {(d[1:] <= d[0]).mean():.3f}')
