"""The batched solvers of src/tta_grid.py against transclip.py / stata.py (default constants), and batch-size invariance.
usage: check_tta_grid.py <ds> <tag index>"""
import sys, time, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'src')
import numpy as np, torch, data, textbank, tta_grid as G, transclip as TC, stata as ST
from lab import TAGS
ds, tag = sys.argv[1], TAGS[int(sys.argv[2])]; X, Y, y, sp, _ = data.pool(ds, tag); B = textbank.load(ds, tag); sc = float(B['scale']); C = Y.shape[1]
for nm, ix in (('val', sp[42][0]), ('test', sp[42][1])):    # agreement only, no accuracy is printed for the test partition
    P = G.Prep(X[ix], B['clf'], sc)
    for h, ref, d in (('TransCLIP', TC.transclip_zs, G.TC_DEFAULT), ('StatA', ST.stata_zs, G.ST_DEFAULT)):
        a = G.run_one(P, h, d).cpu().numpy(); b = ref(X[ix], B['clf'], sc)
        print(ds, tag[:12], nm, h, 'max|diff| %.0e label agreement %.5f' % (np.abs(a - b).max(), (a.argmax(1) == b.argmax(1)).mean()))
v = sp[42][0]; P = G.Prep(X[v], B['clf'], sc)
for h in G.GRID:
    torch.cuda.synchronize(); t = time.time(); S = G.sweep(P, h, y[v], C); t = time.time() - t; cfg = G.select(S, h); rng = np.random.default_rng(0); bad = 0
    for i in rng.choice(len(G.GRID[h]), 25, replace=False):
        p = G.run_one(P, h, G.GRID[h][i]).argmax(1).cpu().numpy(); bad += abs(np.mean([(p[y[v] == c] == c).mean() for c in np.unique(y[v])]) - S[i, 0]) > 2e-3 and S[i, 0] > 0
    print('  ', h, 'sweep %.1fs, val default %.1f best %.1f' % (t, 100 * S[0, 0], 100 * S[:, 0].max()), cfg, 'non-finite', int((S[:, 0] == 0).sum()), 'batched != single:', bad, 'of 25', flush=True)
