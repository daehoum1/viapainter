"""Mean over 5 artist-disjoint seeds; references (Vanilla/CGPR/ZLaP) from hyper2 per-seed CSV on the SAME splits,
CEF (final, hybrid) = hyper2 paper3 Table (mean only)."""
import sys, pandas as pd, numpy as np
REF = './datasets/hyper2/results/supplementary/artist_disjoint/per_seed_results.csv'
BB = {'CLIP (OpenAI)': 'CLIP', 'MetaCLIP': 'MetaCLIP', 'EVA02-CLIP': 'EVA02', 'SigLIP': 'SigLIP'}
CEF = {('wikiart', 'CLIP'): 54.48, ('wikiart', 'MetaCLIP'): 52.03, ('wikiart', 'EVA02'): 56.48, ('wikiart', 'SigLIP'): 54.76,
       ('mp100k', 'CLIP'): 42.09, ('mp100k', 'MetaCLIP'): 40.56, ('mp100k', 'EVA02'): 46.04, ('mp100k', 'SigLIP'): 42.27}
def refs(metric='bAcc'):
    r = pd.read_csv(REF); r = r[(r.metric == metric) & r.experiment.isin(['Vanilla', 'CGPR', 'ZLaP'])]
    r['backbone'] = r.backbone.map(BB); return r.pivot_table(index=['dataset', 'backbone'], columns='experiment', values='score', aggfunc='mean') * 100
if __name__ == '__main__':
    f = sys.argv[1]; col = sys.argv[2] if len(sys.argv) > 2 else None
    d = pd.read_csv(f)
    if 'selected_by' in d: d = d[d.selected_by == 'bacc']
    if col: d = d[d.variant == col]
    ours = d.groupby(['dataset', 'backbone']).bacc.agg(['mean', 'std']) * 100
    R = refs().join(ours, how='inner'); R['CEF'] = [CEF[i] for i in R.index]
    R['d_CGPR'] = R['mean'] - R['CGPR']; R['d_ZLaP'] = R['mean'] - R['ZLaP']; R['d_CEF'] = R['mean'] - R['CEF']
    print(R[['Vanilla', 'CGPR', 'ZLaP', 'CEF', 'mean', 'std', 'd_CGPR', 'd_ZLaP', 'd_CEF']].round(2).to_string())
    print(R.groupby(level=0)[['Vanilla', 'CGPR', 'ZLaP', 'CEF', 'mean', 'd_CGPR', 'd_ZLaP', 'd_CEF']].mean().round(2).to_string())
