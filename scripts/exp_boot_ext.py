"""Round-3 review (R2): uncertainty for the confirmatory evaluations of Table 3.
For each setting (confirmatory protocol on WikiArt / MP100k, WD-Style, SemArt school / period) and backbone, ViaPainter, CGPR
(where it was run) and the setting's strongest baseline (highest mean bAcc among non-ViaPainter methods in the stored results)
are re-run on the SAME splits with the same selection, and their test predictions are saved. A creator-level bootstrap then
resamples whole painters (2,000 draws), recomputes bAcc with painter multiplicities as weights, and averages the ViaPainter -
baseline difference over the five seeds. Revision 1 (R4-2): one multiplicity per painter and draw, shared by the five seeds, so a
painter who occurs in the test partitions of several seeds is resampled together in all of them.
usage: exp_boot_ext.py <setting> <tag>   setting in {confirm-wikiart, confirm-mp100k, wdstyle, semart-school, semart-period}
-> results/exp_boot_ext/<setting>_<tag>.csv and pred/<setting>_<tag>.npz"""
import sys, os, json; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np, pandas as pd
import data, textbank, zoo
from lab import SEEDS, SHORT
import importlib.util as _iu
_sp = _iu.spec_from_file_location('vp_make_tables', './scripts/make_tables.py'); MT = _iu.module_from_spec(_sp); _sp.loader.exec_module(MT)   # hyper2 has a module of the same name on sys.path
setting, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_boot_ext/pred', exist_ok=True)
if setting.startswith('confirm'):
    ds = setting.split('-')[1]; X, Y, y, A, _ = data.heldout(ds, tag); B = textbank.load(ds, tag)
    split = lambda s: np.load(f'results/exp_confirm/splits/{ds}_seed{s}.npz'); R = MT.load('exp_confirm/*.csv'); R = R[R.dataset == ds]
elif setting == 'wdstyle':
    d = pd.read_csv('data_wdstyle/meta.csv'); cls = textbank.WD_STYLES; y = d['style'].map({c: i for i, c in enumerate(cls)}).values; A = d.creator.values
    X = np.load(f'cache/wdstyle_img_{tag}.npz')['X']; B = textbank.load('wdstyle', tag); Y = zoo.softmax(float(B['scale']) * X @ B['clf'].T)
    split = lambda s: np.load(f'results/exp_wdstyle/splits/seed{s}.npz'); R = MT.load('exp_wdstyle/*.csv')
else:
    task = setting.split('-')[1]; d = pd.read_csv('data_semart/semart_tasks.csv'); lab = d[task].values; keep = lab >= 0
    X = np.load(f'cache/semart_{tag}.npz')['X'][keep]; y = lab[keep]; A = d.author.str.lower().str.strip().values[keep]
    B = textbank.load(f'semart-{task}', tag); Y = zoo.softmax(float(B['scale']) * X @ B['clf'].T)
    split = lambda s: np.load(f'results/exp_semart/splits/{task}_seed{s}.npz'); R = MT.load('exp_semart/*.csv'); R = R[R.task == task]
R = R[(R.selected_by == 'bacc') & ~R.method.str.startswith('Ours')]
best = R.groupby('method').bacc.mean().idxmax()
methods = ['Ours'] + (['CGPR'] if 'CGPR' in set(R.method) else []) + ([best] if best != 'CGPR' else [])
C = int(y.max()) + 1; rng = np.random.default_rng(0); NB = 2000
painters, pid = np.unique(A, return_inverse=True)
preds, rows = {}, []
def boot_bacc(pred, idx, W):
    n = np.zeros((len(painters), C)); h = np.zeros_like(n); np.add.at(n, (pid[idx], y[idx]), 1); np.add.at(h, (pid[idx], y[idx]), pred == y[idx])
    d = W @ n
    with np.errstate(invalid='ignore', divide='ignore'): return np.nanmean((W @ h) / np.where(d > 0, d, np.nan), 1)
used = np.unique(pid[np.unique(np.concatenate([split(s)['test'] for s in SEEDS]))]); W = np.zeros((NB, len(painters)))
W[:, used] = rng.multinomial(len(used), np.ones(len(used)) / len(used), size=NB)
diffs = {m: [] for m in methods[1:]}
for s in SEEDS:
    z = split(s); v, t = z['val'], z['test']
    cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
    for m in methods:
        cfg, b, t1 = zoo.run(m, cV, y[v], cT, y[t], 'bacc'); preds[f'{s}|{m}'] = zoo.LAST_PRED.astype(np.int16)
        rows.append(dict(setting=setting, backbone=SHORT.get(tag, tag), seed=s, method=m, bacc=b)); print(setting, tag, s, m, f'{100*b:.2f}', flush=True)
    preds[f'{s}|idx'] = t
    for m in methods[1:]: diffs[m].append(boot_bacc(preds[f'{s}|Ours'], t, W) - boot_bacc(preds[f'{s}|{m}'], t, W))
np.savez_compressed(f'results/exp_boot_ext/pred/{setting}_{tag}.npz', **preds)
out = []
for m, dl in diffs.items():
    dd = np.mean(dl, 0)
    out.append(dict(setting=setting, backbone=SHORT.get(tag, tag), baseline=m, role='CGPR' if m == 'CGPR' else 'strongest', mean=100 * dd.mean(),
                    lo=100 * np.percentile(dd, 2.5), hi=100 * np.percentile(dd, 97.5), p_gt0=float((dd > 0).mean())))
pd.DataFrame(out).to_csv(f'results/exp_boot_ext/{setting}_{tag}.csv', index=False); pd.DataFrame(rows).to_csv(f'results/exp_boot_ext/{setting}_{tag}_runs.csv', index=False)
print(pd.DataFrame(out).round(2).to_string())
