"""Collect every results CSV into one markdown report section (means over 5 seeds, bAcc-selected unless noted)."""
import sys, os, pandas as pd, numpy as np
sys.path.insert(0, 'scripts'); from summary import refs, CEF
out = []
def piv(d, col='variant', metric='bacc', sel='bacc'):
    if 'selected_by' in d: d = d[d.selected_by == sel]
    return (d.groupby(['dataset', 'backbone', col])[metric].mean() * 100).unstack(col)
R = refs(); R['CEF'] = [CEF[i] for i in R.index]
for f in ('main_d0', 'main_kbmix', 'main_d1', 'main_d2'):
    p = f'results/{f}.csv'
    if not os.path.exists(p): continue
    d = pd.read_csv(p); d = d[d.selected_by == 'bacc']
    m = d.groupby(['dataset', 'backbone']).bacc.agg(['mean', 'std']) * 100
    T = R.join(m, how='inner'); T['vsCGPR'] = T['mean'] - T.CGPR; T['vsCEF'] = T['mean'] - T.CEF
    # per-seed wins vs CGPR/ZLaP from hyper2 per-seed rows
    out.append(f'## {f}\n' + T.round(2).to_markdown() + '\n\n' + T.groupby(level=0).mean().round(2).to_markdown() + '\n')
for f in ('controls_d0', 'controls_kbmix'):
    p = f'results/{f}.csv'
    if os.path.exists(p):
        d = pd.read_csv(p); t = piv(d); out.append(f'## {f}\n' + t.round(2).to_markdown() + '\n\n' + t.groupby(level=0).mean().round(2).to_markdown() + '\n')
        full = d[d.variant == 'full']
        s = full.groupby(['dataset', 'backbone'])[['bacc_inKB', 'van_inKB', 'bacc_outKB', 'van_outKB', 'frac_test_inKB']].mean() * 100
        s['gain_inKB'] = s.bacc_inKB - s.van_inKB; s['gain_outKB'] = s.bacc_outKB - s.van_outKB
        out.append(f'### {f}: painter-in-KB vs not (test images)\n' + s.round(2).to_markdown() + '\n')
for f in ('ablation_d0', 'ablation_kbmix', 'ablation_chils'):
    p = f'results/{f}.csv'
    if os.path.exists(p):
        d = pd.read_csv(p); t = piv(d); order = [c for c in ['Vanilla', 'Refine only (no KB)', 'KB only', 'KB + LP', 'KB + LP + balance', 'Full'] if c in t]
        t = t[order]; out.append(f'## {f} (bAcc)\n' + t.round(2).to_markdown() + '\n\n' + t.groupby(level=0).mean().round(2).to_markdown() + '\n')
        t1 = piv(d, metric='top1', sel='top1')[order]; out.append(f'## {f} (Top-1, Top-1-selected)\n' + t1.groupby(level=0).mean().round(2).to_markdown() + '\n')
open('results/REPORT_tables.md', 'w').write('\n'.join(out)); print('\n'.join(out))
