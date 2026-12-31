"""Revision 1 (R4-2, R2-5), from the SAVED test predictions of exp_boot_ext.py (no method is run).
joint : painter bootstrap with ONE multiplicity per painter and draw, shared by all five seeds, so a painter that occurs in the
        test partitions of several seeds is resampled together in all of them (the submitted Table 8 drew painters per seed).
subset: MP100k confirmatory protocol by painter group: painters of the pooled test partitions inspected during development
        (seeds 42, 43) against all others; classes without test images in a group are left out of that group's mean.
usage: an_boot_joint.py joint <pred file>... | subset | merge"""
import sys, glob, os; sys.path.insert(0, 'src'); sys.path.insert(0, './external/hyper2_analysis')
import numpy as np, pandas as pd, data, textbank
from lab import TAGS, SEEDS, SHORT
OUT = 'results/an_boot_joint'; os.makedirs(OUT, exist_ok=True); NB = 2000
def classwise(pred, yy, pid, W, C):
    """weighted recalls through (painter x class) counts: exact and far cheaper than image-level weights"""
    n = np.zeros((W.shape[1], C)); h = np.zeros_like(n); np.add.at(n, (pid, yy), 1); np.add.at(h, (pid, yy), pred == yy)
    with np.errstate(all='ignore'): return np.nanmean((W @ h) / np.where(W @ n > 0, W @ n, np.nan), 1)
def meta(st, tag):
    if st.startswith('confirm'): _, _, y, A, _ = data.heldout(st.split('-')[1], tag)
    elif st == 'wdstyle':
        d = pd.read_csv('data_wdstyle/meta.csv'); y = d['style'].map({c: i for i, c in enumerate(textbank.WD_STYLES)}).values; A = d.creator.values
    else:
        d = pd.read_csv('data_semart/semart_tasks.csv'); l = d[st.split('-')[1]].values; k = l >= 0; y = l[k]; A = d.author.str.lower().str.strip().values[k]
    return np.asarray(y), np.asarray(A).astype(str)
ms_ = lambda z: [k.split('|')[1] for k in z.files if k.startswith('42|') and not k.endswith('|idx') and not k.endswith('|Ours')]
def joint(f, keep=None, name=None):
    base = os.path.basename(f)[:-4]; st, tag = base.split('_', 1); y, A = meta(st, tag); C = int(y.max()) + 1; u, pid = np.unique(A, return_inverse=True); z = np.load(f)
    use = np.unique(np.concatenate([z[f'{s}|idx'] for s in SEEDS])); use = use if keep is None else use[keep[use]]; pool = np.unique(pid[use])
    W = np.zeros((NB, len(u))); W[:, pool] = np.random.default_rng(0).multinomial(len(pool), np.ones(len(pool)) / len(pool), size=NB); one = np.zeros((1, len(u))); one[:, pool] = 1; rows = []
    for m in ms_(z):
        d, p = [], []
        for s in SEEDS:
            t = z[f'{s}|idx']; q = np.ones(len(t), bool) if keep is None else keep[t]; g = lambda k, w: classwise(z[f'{s}|{k}'][q], y[t][q], pid[t][q], w, C)
            d.append(g('Ours', W) - g(m, W)); p.append((g('Ours', one)[0], g(m, one)[0]))
        dd = 100 * np.mean(d, 0); o, b = 100 * np.mean(p, 0)
        nt = np.array([len(np.unique(pid[z[f'{s}|idx']])) for s in SEEDS]); allp = np.concatenate([np.unique(pid[z[f'{s}|idx']]) for s in SEEDS])
        rows.append(dict(setting=name or st, backbone=SHORT.get(tag, tag), baseline=m, ours=o, base=b, diff=o - b, mean=dd.mean(), lo=np.percentile(dd, 2.5), hi=np.percentile(dd, 97.5), painters=len(pool), images=len(use), painters_per_test=nt.mean(), in_2plus_tests=float((np.bincount(allp)[np.unique(allp)] > 1).mean()), won=int(sum(a > c for a, c in p))))
    return rows
if sys.argv[1] == 'joint':
    for f in sys.argv[2:]: pd.DataFrame(joint(f)).to_csv(f'{OUT}/{os.path.basename(f)[:-4]}.csv', index=False)
elif sys.argv[1] == 'subset':
    _, _, _, sp, ap = data.pool('mp100k', TAGS[0]); ap = np.asarray(ap).astype(str); insp = set(ap[sp[42][1]]) | set(ap[sp[43][1]]); R = []
    for tag in TAGS:
        _, A = meta('confirm-mp100k', tag); new = ~np.isin(A, list(insp)); f = f'results/exp_boot_ext/pred/confirm-mp100k_{tag}.npz'
        R += joint(f, new, 'not inspected') + joint(f, ~new, 'inspected')
    pd.DataFrame(R).to_csv('results/an_mp100k_painter_groups.csv', index=False); print(pd.DataFrame(R).round(2).to_string())
else:
    R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{OUT}/*.csv'))], ignore_index=True); R.to_csv('results/an_boot_joint.csv', index=False)
    old = pd.concat([pd.read_csv(f) for f in glob.glob('results/exp_boot_ext/*.csv') if not f.endswith('_runs.csv')]).set_index(['setting', 'backbone', 'baseline'])
    R = R.join(old[['mean', 'lo', 'hi']].rename(columns=lambda c: 'old_' + c), on=['setting', 'backbone', 'baseline'])
    print(R[['setting', 'backbone', 'baseline', 'diff', 'old_mean', 'old_lo', 'old_hi', 'mean', 'lo', 'hi', 'won']].round(1).to_string())
    print('mean width: per seed %.2f, joint %.2f | smallest lower end: per seed %.2f, joint %.2f | intervals with 0: %d of %d' % ((R.old_hi - R.old_lo).mean(), (R.hi - R.lo).mean(), R.old_lo.min(), R.lo.min(), (R.lo <= 0).sum(), len(R)))
    print('painters in >=2 test partitions, by setting:', R.groupby('setting').in_2plus_tests.mean().round(3).to_dict())
