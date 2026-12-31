"""Examples: test images (seed 42) fixed by the method, with the top-3 KB painters the VLM matched and the image's true painter."""
import sys, json; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
from lab import *; from pipeline import Runner; from methods import T
ds, tg = sys.argv[1], sys.argv[2]
P = Pool(ds, tg); kb = np.load(f'cache/kbmix_{ds}_U_{tg}.npz', allow_pickle=True); A = P.artists(); paths = P.paths()
d = pd.read_csv('results/main_kbmix.csv'); cfg = json.loads(d[(d.dataset == ds) & (d.backbone == SHORT[tg]) & (d.seed == 42) & (d.selected_by == 'bacc')].cfg.iloc[0])
R = Runner(P.X, P.Y, kb['E'], kb['M']); p = R.scores(*cfg).argmax(1).cpu().numpy(); van = P.Y.argmax(1); y = P.labels
v, t = P.splits[42]; rng = np.random.default_rng(0); S = T(P.X) @ T(kb['E']).T
fixed = [i for i in t if van[i] != y[i] and p[i] == y[i]]; broke = [i for i in t if van[i] == y[i] and p[i] != y[i]]
print(ds, SHORT[tg], 'cfg', cfg, 'fixed', len(fixed), 'broken', len(broke))
for tag, pool in (('FIXED', fixed), ('BROKEN', broke)):
    for i in rng.choice(pool, 4, replace=False):
        top = S[i].topk(3).indices.cpu().numpy()
        print(f' {tag} {paths[i].split("/")[-1][:40]:40s} true={P.class_names[y[i]]:22s} vanilla={P.class_names[van[i]]:22s} ours={P.class_names[p[i]]:22s} painter={A[i]} | top KB painters: {[str(kb["names"][j]) for j in top]}')
