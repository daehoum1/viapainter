"""Wall-clock of selection (full grid on validation) + test run, one method at a time in one process, on an otherwise
idle machine: WikiArt and MP100k, CLIP B/32, seeds 42-44. -> results/timing.csv"""
import os, sys, time; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
import data, textbank, zoo
rows = []; M = os.environ['VP_TIME'].split(',') if 'VP_TIME' in os.environ else ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'CHiLS', 'Ours (inductive)', 'kNN-SP', 'ZLaP', 'CGPR', 'TransCLIP', 'StatA', 'Ours']   # with TTA_GRID=1, TransCLIP and StatA include their search
for ds in ('wikiart', 'mp100k'):
    X, Y, y, sp, _ = data.pool(ds, 'ViT-B-32_openai'); B = textbank.load(ds, 'ViT-B-32_openai')
    for s in (42, 43, 44):
        v, t = sp[s]
        for m in M:
            cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
            torch.cuda.synchronize(); t0 = time.perf_counter(); zoo.run(m, cV, y[v], cT, y[t]); torch.cuda.synchronize()
            rows.append(dict(dataset=ds, seed=s, method=m, seconds=time.perf_counter() - t0, grid=len(zoo.METHODS[m][0]) if m in zoo.METHODS else None))
        print(ds, s, flush=True)
r = pd.DataFrame(rows); r.to_csv('results/timing_tuned.csv' if 'TTA_GRID' in os.environ else 'results/timing.csv', index=False); print(r.groupby(['dataset', 'method']).seconds.median().unstack(0).round(2))
