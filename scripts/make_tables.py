"""Every number in the manuscript comes from here: results/*.csv -> paper/tables/*.tex and paper/numbers.tex.
Run after all experiments; it never runs a method."""
import os, glob, json, sys, re
import numpy as np, pandas as pd
from scipy import stats
R = os.environ.get('VP_RESULTS', './results'); OUT = os.environ.get('VP_TABLES', './paper/revision1/manuscript/tables'); os.makedirs(OUT, exist_ok=True)
BB = ['CLIP', 'MetaCLIP', 'EVA02', 'SigLIP']; BBL = ['ViT-L-14_openai', 'SO400M-SigLIP-384']
BBNAME = {'CLIP': 'CLIP', 'MetaCLIP': 'MetaCLIP', 'EVA02': 'EVA02', 'SigLIP': 'SigLIP', 'ViT-L-14_openai': 'CLIP L/14', 'SO400M-SigLIP-384': 'SigLIP SO400M'}
DS = ['wikiart', 'mp100k']; DSN = {'wikiart': 'WikiArt', 'mp100k': 'MP100k'}
IND = ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'CHiLS', 'Ours (inductive)']
TRA = ['kNN-SP', 'ZLaP', 'DCLIP+ZLaP', 'CuPL+ZLaP', 'CGPR', 'TransCLIP', 'StatA', 'Ours', 'Ours (no labels)']   # 'Ours (no labels)': fixed config, no validation labels
NAME = {'Ours (inductive)': 'ViaPainter (inductive)', 'Ours': 'ViaPainter', 'Ours (no labels)': 'ViaPainter, no labels', 'Ours (strict KB)': 'ViaPainter, benchmark painters removed', 'Ours (strict KB, dataset)': 'ViaPainter, every dataset painter removed', 'CuPL': 'CuPL+e', 'CuPL+ZLaP': 'CuPL+e + ZLaP', 'DCLIP+ZLaP': 'DCLIP + ZLaP',
        'Ours-KB+TransCLIP': 'TransCLIP + painters', 'Ours-KB+StatA': 'StatA + painters', 'Ours-KB+ZLaP': 'ZLaP + painters', 'Ours-KB+kNN-SP': 'kNN-SP + painters'}
NUM = {}

def _load(pattern):
    fs = glob.glob(f'{R}/{pattern}')
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

V2 = {'exp_main': ['exp_main_v2', 'exp_main_stata', 'exp_main_nolabel', 'exp_main_grid', 'exp_main_r5'], 'exp_heldout': ['exp_heldout_v2', 'exp_heldout_stata', 'exp_heldout_nolabel', 'exp_heldout_grid', 'exp_heldout_r5'],
      'exp_plug': ['exp_plug_v2'], 'exp_image': ['exp_image_v2', 'exp_image_stata', 'exp_image_grid', 'exp_image_r5'],
      'exp_semart': ['exp_semart_v2', 'exp_semart_stata', 'exp_semart_nolabel', 'exp_semart_r4', 'exp_semart_grid', 'exp_semart_r5'],
      'exp_confirm': ['exp_confirm_nolabel', 'exp_confirm_lex', 'exp_confirm_grid', 'exp_confirm_r5'],
      'exp_wdstyle': ['exp_wdstyle_nolabel', 'exp_wdstyle_lex', 'exp_wdstyle_grid', 'exp_wdstyle_r5']}   # *_lex: removal with lexical alias matching (round 3)
# revision 1: *_grid = TransCLIP / StatA tuned on validation (tta_grid.py); *_r5 = ViaPainter without the self-training step.
# The results behind the submitted paper are kept in results_submitted/.
def load(pattern):
    """Round-1 revision: rows re-run later (entity-level KB, then the corrected StatA) replace earlier rows of the same
    (dataset/task, backbone, method); baselines untouched by the changes keep their original rows."""
    d = _load(pattern); top = pattern.split('/')[0]
    for newdir in V2.get(top, []):
        n = _load(pattern.replace(top, newdir, 1))
        if not len(n): continue
        k = 'task' if 'task' in n else 'dataset'
        if top == 'exp_plug' and newdir == 'exp_plug_v2': d = n; continue
        if len(d):
            drop = set(map(tuple, n[[k, 'backbone', 'method']].drop_duplicates().values))
            d = d[[tuple(r) not in drop for r in d[[k, 'backbone', 'method']].values]]
            d = pd.concat([d, n], ignore_index=True)
        else: d = n
    return d

def cell(x, bold=False, std=None):
    s = f'{100*x:.1f}' + (f'{{\\scriptsize$\\pm${100*std:.1f}}}' if std is not None else '')
    return f'\\textbf{{{s}}}' if bold else s

def nb_ci(d, n_test, n_val, alpha=0.05):
    """Nadeau-Bengio corrected resampled t: mean diff, CI half-width, p (two-sided)."""
    d = np.asarray(d, float); J = len(d); m = d.mean(); v = d.var(ddof=1)
    se = np.sqrt((1 / J + n_test / n_val) * v) if v > 0 else 1e-12
    t = m / se; p = 2 * stats.t.sf(abs(t), J - 1); h = stats.t.ppf(1 - alpha / 2, J - 1) * se
    return m, h, p

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); adj = np.empty_like(ps); run = 0
    for r, i in enumerate(o): run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1, run)
    return adj

def main_table(df, metric, fname, caption_metric, prefix=''):
    df = df[df.selected_by == metric]
    piv = df.groupby(['method', 'dataset', 'backbone'])[metric].agg(['mean', 'std'])
    cols = [(d, b) for d in DS for b in BB]
    lines = ['\\begin{tabular}{l' + 'c' * 4 + 'c' + 'c' * 4 + 'c}', '\\toprule',
             ' & \\multicolumn{5}{c}{WikiArt} & \\multicolumn{5}{c}{MP100k}\\\\', '\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}',
             'Method & ' + ' & '.join(BB) + ' & Mean & ' + ' & '.join(BB) + ' & Mean\\\\', '\\midrule']
    for gname, group in (('Inductive', IND), ('Transductive', TRA)):
        lines.append(f'\\multicolumn{{11}}{{l}}{{\\emph{{{gname}}}}}\\\\')
        best = {c: max(piv.loc[(m, *c), 'mean'] for m in group if (m, *c) in piv.index) for c in cols}
        bestm = {d: max(np.mean([piv.loc[(m, d, b), 'mean'] for b in BB]) for m in group if all((m, d, b) in piv.index for b in BB)) for d in DS}
        for m in group:
            if not all((m, *c) in piv.index for c in cols): continue
            row = [NAME.get(m, m)]
            for d in DS:
                for b in BB:
                    mu, sd = piv.loc[(m, d, b)]; row.append(cell(mu, abs(mu - best[(d, b)]) < 1e-12, sd))
                mm = np.mean([piv.loc[(m, d, b), 'mean'] for b in BB]); row.append(cell(mm, abs(mm - bestm[d]) < 1e-12))
                NUM[f'{prefix}{metric}{m}{d}'] = 100 * mm
            lines.append(' & '.join(row) + '\\\\')
        lines.append('\\midrule')
    lines[-1] = '\\bottomrule'; lines.append('\\end{tabular}')
    open(f'{OUT}/{fname}', 'w').write('\n'.join(lines))

def paired_table(df, refs, fname, metric='bacc', prefix='', sizes=None):
    """Ours vs each reference, bAcc and Top-1 (each with its own selection): mean diff, min pair diff, Holm-significant
    pairs (Nadeau-Bengio corrected t), runs won."""
    nv = {'wikiart': 4613, 'mp100k': 6878}; nt = {'wikiart': 15834, 'mp100k': 25093}
    if sizes: nt, nv = sizes
    lines = ['\\begin{tabular}{lcccccccc}', '\\toprule', ' & \\multicolumn{4}{c}{bAcc} & \\multicolumn{4}{c}{Top-1}\\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
             'ViaPainter vs. & Mean $\\Delta$ & Min & Holm & Won & Mean $\\Delta$ & Min & Holm & Won\\\\', '\\midrule']
    for r in refs:
        cells = []
        for metric in ('bacc', 'top1'):
            d0 = df[df.selected_by == metric]; o = d0[d0.method == 'Ours'].set_index(['dataset', 'backbone', 'seed'])[metric]
            x = d0[d0.method == r].set_index(['dataset', 'backbone', 'seed'])[metric]
            d = (o - x).dropna(); res = []
            for (ds, b), g in d.groupby(level=[0, 1]): res.append((ds, b) + nb_ci(g.values, nt[ds], nv[ds]))
            ps = holm([r_[4] for r_ in res]); sig = sum((p < 0.05) and (r_[2] > 0) for p, r_ in zip(ps, res)); pm = [r_[2] for r_ in res]
            k = f'{prefix}vs{r}{metric}'; NUM[k] = 100 * d.mean(); NUM[f'{k}min'] = 100 * min(pm); NUM[f'{k}sig'] = sig; NUM[f'{k}won'] = int((d > 0).sum()); NUM[f'{k}n'] = len(d)
            cells += [f'{100*d.mean():+.1f}', f'{100*min(pm):+.1f}', f'{sig}/{len(res)}', f'{int((d>0).sum())}/{len(d)}']
        lines.append(f'{NAME.get(r, r)} & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/{fname}', 'w').write('\n'.join(lines))

def write_numbers():
    with open(os.path.join(os.path.dirname(OUT.rstrip('/')), 'numbers.tex'), 'w') as f:
        f.write('% generated by scripts/make_tables.py\n\\providecommand{\\NUM}[1]{#1}\n')
        for k, v in sorted(NUM.items()):
            W = dict(zip('0123456789', ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']))
            key = ''.join(W.get(ch, ch) for ch in k.replace('mp100k', 'MP').replace('wikiart', 'WA') if ch.isalnum())
            if isinstance(v, (float, np.floating)): txt = f'{v:.1f}'
            elif isinstance(v, (int, np.integer)): txt = f'{int(v):,}'.replace(',', '{,}')   # thousands separators, e.g. 2{,}923
            else: txt = str(v)
            if re.match(r'^-\d', txt): txt = '$-$' + txt[1:]                              # typographic minus
            f.write(f'% {k}\n\\newcommand{{\\N{key}}}{{{txt}}}\n')
    json.dump({k: (v if isinstance(v, str) else float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in NUM.items()}, open(f'{R}/numbers.json', 'w'), indent=1)

# ---------------------------------------------------------------- secondary tables
def simple_table(df, methods, cols, colname, fname, metric='bacc', group=None, fmt_std=True, header=None):
    """rows = methods, columns = values of `colname` (e.g. backbone), cells mean(+-std) over seeds."""
    df = df[df.selected_by == metric] if 'selected_by' in df else df
    piv = df.groupby(['method', colname])[metric].agg(['mean', 'std'])
    lines = ['\\begin{tabular}{l' + 'c' * (len(cols) + 1) + '}', '\\toprule',
             (header or 'Method') + ' & ' + ' & '.join(BBNAME.get(c, c) for c in cols) + ' & Mean\\\\', '\\midrule']
    best = {c: max([piv.loc[(m, c), 'mean'] for m in methods if (m, c) in piv.index] or [np.nan]) for c in cols}
    for m in methods:
        if not all((m, c) in piv.index for c in cols): continue
        vals = [piv.loc[(m, c)] for c in cols]; mm = np.mean([v['mean'] for v in vals])
        lines.append(NAME.get(m, m) + ' & ' + ' & '.join(cell(v['mean'], abs(v['mean'] - best[c]) < 1e-12, v['std'] if fmt_std else None) for v, c in zip(vals, cols)) + f' & {100*mm:.1f}\\\\')
        NUM[f'{fname}{m}'] = 100 * mm
    lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/{fname}.tex', 'w').write('\n'.join(lines))

LABEL = {'full KB': 'Full KB', 'no test painter in KB': 'Test-partition painters removed', 'no pooled painter in KB (strict)': 'All pooled painters removed',
         'no dataset artist at all': 'Every WikiArt/MP100k artist removed', 'shuffled painter->style map': 'Painter$\\to$style map shuffled',
         'fictitious painter names': 'Fictitious painter names', 'entity: CHiLS sub-categories': 'Intermediate: CHiLS sub-categories',
         'entity: DCLIP descriptors': 'Intermediate: DCLIP descriptors', 'entity: CGPR concepts': 'Intermediate: CGPR concepts',
         'map: list membership only': 'Map: list membership only', 'map: LLM distribution only': 'Map: LLM distribution only',
         'KB: single draw d0': 'Single draw 1', 'KB: single draw d1': 'Single draw 2', 'KB: single draw d2': 'Single draw 3',
         'KB: Haiku 4.5 draw': 'Single draw, Claude Haiku 4.5', 'KB: Opus 5.5 draw': 'Single draw, Claude Opus 5.5',
         'KB: 10 per style': 'First 10 names per style', 'KB: 25 per style': 'First 25 names per style', 'KB: 50 per style': 'First 50 names per style',
         'cleaned KB': 'Cleaned KB (qualifiers, duplicates removed)', 'template: single': 'Template: ``a painting by \\{name\\}.\'\' only',
         'template: bare name': 'Template: bare name', 'template: a photo of': 'Template: ``a photo of \\{name\\}.\'\'',
         'no painter evidence (refinement only)': 'Refinement only (no painters)', 'painter evidence only (lambda=1, inductive)': 'Painter evidence only ($\\lambda{=}1$), inductive',
         'hard painter (tau=1e-4), fused, inductive': 'Hard painter assignment, fused, inductive', 'fused, inductive': 'Fused, inductive',
         '+ label propagation': '\\;+ label propagation', '+ uniform balancing': '\\;+ uniform balancing', '+ prior-aware balancing': '\\;+ prior-aware balancing',
         '+ prior-aware balancing (full)': '\\;+ prior-aware balancing (full ViaPainter)', '+ self-training (not used)': '\\;+ self-training (not used)',
         '+ pseudo-label probe (full)': '\\;+ self-training (full ViaPainter)', 'labels: 10% of validation': 'Selection on 10\\% of validation labels',
         'labels: 5% of validation': 'Selection on 5\\% of validation labels', 'labels: 1% of validation': 'Selection on 1\\% of validation labels',
         'labels: none (fixed default config)': 'No labels (fixed configuration)'}

def dataset_mean_table(df, rows, col, fname, rowname='Variant', metric='bacc', modes=None):
    """rows = values of `col`; columns = dataset (mean over backbones x seeds), optionally per mode."""
    lines = []
    modes = modes or [None]
    head = ' & '.join(f'{DSN[d]}' + (f' ({m})' if m else '') for m in modes for d in DS)
    lines += ['\\begin{tabular}{l' + 'c' * (len(DS) * len(modes)) + '}', '\\toprule', f'{rowname} & {head}\\\\', '\\midrule']
    for r in rows:
        cells = []
        for m in modes:
            for d in DS:
                x = df[(df[col] == r) & (df.dataset == d) & ((df['mode'] == m) if m else True)][metric]
                cells.append(f'{100*x.mean():.1f}' if len(x) else '--'); NUM[f'{fname}{r}{m or ""}{d}'] = 100 * x.mean() if len(x) else float('nan')
        lines.append(f'{LABEL.get(r, r)} & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/{fname}.tex', 'w').write('\n'.join(lines))

def secondary():
    H = load('exp_heldout/*.csv')
    if len(H):
        for d in DS:
            h = H[(H.dataset == d) & H.backbone.isin(BB)]
            if len(h): simple_table(h, IND + TRA, BB, 'backbone', f'tab_heldout_{d}')
        Hb = H[H.backbone.isin(BB)]
        if Hb.dataset.nunique() == 2: main_table(Hb, 'bacc', 'tab_heldout.tex', 'bAcc', prefix='held')
    Mech = load('exp_mech/*.csv'); Rv = load('exp_review/*.csv')
    if len(Rv): Mech = pd.concat([Mech, Rv[~Rv.variant.str.startswith('batch') & (Rv.variant != 'CHiLS-painters (inductive)')]], ignore_index=True)
    Lx = _load('exp_mech_lex/*.csv')   # round 3: removal controls re-run with lexical alias matching
    if len(Lx):
        drop = set(map(tuple, Lx[['dataset', 'backbone', 'variant']].drop_duplicates().values))
        Mech = pd.concat([Mech[[tuple(r) not in drop for r in Mech[['dataset', 'backbone', 'variant']].values]], Lx], ignore_index=True)
    Au = _load('exp_removal_audit/*.csv')
    if len(Au):
        Mech = pd.concat([Mech[Mech.variant != 'no dataset artist at all'],
                          Au[(Au.variant == 'entity + lexical removal') & Au.backbone.isin(BB)].assign(variant='no dataset artist at all')], ignore_index=True)
    if len(Mech):
        rows = ['full KB', 'no test painter in KB', 'no pooled painter in KB (strict)', 'no dataset artist at all', 'shuffled painter->style map', 'fictitious painter names',
                'entity: CHiLS sub-categories', 'entity: DCLIP descriptors', 'entity: CGPR concepts']
        dataset_mean_table(Mech, rows, 'variant', 'tab_mech', modes=['ind', 'full'])
        rows2 = ['full KB', 'map: list membership only', 'map: LLM distribution only', 'KB: single draw d0', 'KB: single draw d1', 'KB: single draw d2',
                 'KB: Haiku 4.5 draw', 'KB: Opus 5.5 draw', 'KB: 10 per style', 'KB: 25 per style', 'KB: 50 per style', 'cleaned KB',
                 'template: single', 'template: bare name', 'template: a photo of']
        rows2 = [r for r in rows2 if r in set(Mech.variant)]
        dataset_mean_table(Mech, rows2, 'variant', 'tab_kbdesign', modes=['ind', 'full'])
    if len(Rv):
        bt = Rv[Rv.variant.str.startswith('batch')]; M0 = load('exp_main/*.csv'); M0 = M0[M0.backbone.isin(BB) & (M0.selected_by == 'bacc')]
        lines = ['\\begin{tabular}{lcc}', '\\toprule', 'Test images processed together & WikiArt & MP100k\\\\', '\\midrule']
        for lab, src in [('1 (inductive variant)', M0[M0.method == 'Ours (inductive)'])] + [(b.split()[1], bt[bt.variant == b]) for b in ('batch 50', 'batch 200', 'batch 1000', 'batch 5000')] + [('all ($\\approx$16k / 25k)', M0[M0.method == 'Ours'])]:
            cells = [f"{100*src[src.dataset == d].bacc.mean():.1f}" for d in DS]
            for d, c in zip(DS, cells): NUM[f'batch{lab.split()[0]}{d}'] = float(c)
            lines.append(f'{lab} & ' + ' & '.join(cells) + '\\\\')
        lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_batch.tex', 'w').write('\n'.join(lines))
        ch = Rv[Rv.variant == 'CHiLS-painters (inductive)']
        for d in DS: NUM[f'chilspainters{d}'] = 100 * ch[ch.dataset == d].bacc.mean()
    Ab = load('exp_abl/*.csv')
    if len(Ab):
        a = Ab[Ab.selected_by.isin(['bacc', 'none'])]
        rows = ['no painter evidence (refinement only)', 'painter evidence only (lambda=1, inductive)', 'hard painter (tau=1e-4), fused, inductive', 'fused, inductive',
                '+ label propagation', '+ uniform balancing', '+ prior-aware balancing', '+ prior-aware balancing (full)', '+ self-training (not used)', '+ pseudo-label probe (full)',
                'labels: 10% of validation', 'labels: 5% of validation', 'labels: 1% of validation', 'labels: none (fixed default config)']
        dataset_mean_table(a, [r for r in rows if r in set(a.variant)], 'variant', 'tab_ablation')
    S = load('exp_semart/*.csv')
    if len(S):
        for task in ('school', 'period'):
            s = S[S.task == task]
            if len(s): simple_table(s, [m for m in IND + TRA + ['Ours-KB+TransCLIP'] if m in set(s.method)], [b for b in BB + BBL if BBNAME[b] in set(s.backbone) or b in set(s.backbone)], 'backbone', f'tab_semart_{task}')
    L = load('exp_main/*.csv'); L = L[~L.backbone.isin(BB)] if len(L) else L
    if len(L):
        for d in DS:
            l = L[L.dataset == d]
            if len(l): simple_table(l, [m for m in IND + TRA if m in set(l.method)], [b for b in BBL if b in set(l.backbone)], 'backbone', f'tab_large_{d}')
    I = load('exp_image/*.csv')
    if len(I):
        for d in DS:
            i = I[I.dataset == d]
            if len(i): simple_table(i, [m for m in IND + TRA if m in set(i.method)], BB, 'backbone', f'tab_image_{d}')
    P = load('exp_plug/*.csv'); M = load('exp_main/*.csv')
    if len(P) and len(M):
        both = pd.concat([P, M[M.method.isin(['kNN-SP', 'ZLaP', 'TransCLIP', 'Ours-KB+TransCLIP', 'StatA', 'Ours-KB+StatA'])]])
        rows = []
        for host, plug in (('kNN-SP', 'Ours-KB+kNN-SP'), ('ZLaP', 'Ours-KB+ZLaP'), ('TransCLIP', 'Ours-KB+TransCLIP'), ('StatA', 'Ours-KB+StatA')):
            r = [host]
            for d in DS:
                b = both[(both.dataset == d) & (both.selected_by == 'bacc') & both.backbone.isin(BB)]
                x0 = b[b.method == host].groupby(['backbone', 'seed']).bacc.mean(); x1 = b[b.method == plug].groupby(['backbone', 'seed']).bacc.mean()
                dd = (x1 - x0).dropna(); r += [f'{100*x0.mean():.1f}', f'{100*x1.mean():.1f}', f'{100*dd.mean():+.1f}', f'{int((dd>0).sum())}/{len(dd)}']
                NUM[f'plug{host}{d}'] = 100 * dd.mean()
            rows.append(' & '.join(r) + '\\\\')
        open(f'{OUT}/tab_plug.tex', 'w').write('\n'.join(['\\begin{tabular}{lcccccccc}', '\\toprule',
            ' & \\multicolumn{4}{c}{WikiArt} & \\multicolumn{4}{c}{MP100k}\\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}',
            'Host & alone & +painters & $\\Delta$ & won & alone & +painters & $\\Delta$ & won\\\\', '\\midrule'] + rows + ['\\bottomrule', '\\end{tabular}']))


def recognition_table():
    """Frozen VLMs recognize painters: identification among all KB painters (images whose painter is in the KB), and
    style bAcc of vanilla / the top-1 painter's style (hard) / the soft marginal (tau=0.01, lambda=1, no tuning)."""
    f = f'{R}/an_recognition_lex.csv' if os.path.exists(f'{R}/an_recognition_lex.csv') else f'{R}/an_recognition.csv'
    if not os.path.exists(f): return
    d = pd.read_csv(f); d = d[d.split == 'pool']
    order = BB + BBL; lines = ['\\begin{tabular}{llcccccc}', '\\toprule',
        ' & & \\multicolumn{2}{c}{Painter identification} & \\multicolumn{3}{c}{Style bAcc (all images)} & \\\\', '\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}',
        'Dataset & Backbone & Top-1 & Top-5 & Vanilla & Top painter & Soft ($\\tau{=}0.01$) & $|\\mathcal{A}|$\\\\', '\\midrule']
    for ds in DS:
        for b in order:
            r = d[(d.dataset == ds) & (d.backbone == BBNAME.get(b, b).replace('CLIP L/14', 'ViT-L-14_openai').replace('SigLIP SO400M', 'SO400M-SigLIP-384'))]
            if not len(r): r = d[(d.dataset == ds) & (d.backbone == b)]
            if not len(r): continue
            r = r.iloc[0]
            lines.append(f"{DSN[ds]} & {BBNAME.get(b, b)} & {100*r.painter_top1_inKB:.1f} & {100*r.painter_top5_inKB:.1f} & {100*r.style_vanilla_bacc_all:.1f} & {100*r.style_via_painter_bacc_all:.1f} & {100*r.style_soft_painters_bacc_all:.1f} & {int(r.n_kb):,}\\\\".replace(',', '{,}'))
        lines.append('\\midrule')
    lines[-1] = '\\bottomrule'; lines.append('\\end{tabular}')
    open(f'{OUT}/tab_recognition.tex', 'w').write('\n'.join(lines))
    NUM['recogtopfivemin'] = 100 * d.painter_top5_inKB.min(); NUM['recogtopfivemax'] = 100 * d.painter_top5_inKB.max()
    NUM['recogtoponemin'] = 100 * d.painter_top1_inKB.min(); NUM['recogtoponemax'] = 100 * d.painter_top1_inKB.max()
    NUM['recogsoftwins'] = int((d.style_soft_painters_bacc_all > d.style_via_painter_bacc_all).sum()); NUM['recogn'] = len(d)
    for ds in DS:
        x = d[d.dataset == ds]; h = (x.style_via_painter_bacc_all - x.style_vanilla_bacc_all) * 100; so = (x.style_soft_painters_bacc_all - x.style_vanilla_bacc_all) * 100
        NUM[f'hard{ds}min'] = f'{h.min():+.1f}'.replace('-', '$-$'); NUM[f'hard{ds}max'] = f'{h.max():+.1f}'.replace('-', '$-$')
        NUM[f'soft{ds}min'] = so.min(); NUM[f'soft{ds}max'] = so.max()
        NUM[f'topfive{ds}min'] = 100 * x.painter_top5_inKB.min(); NUM[f'topfive{ds}max'] = 100 * x.painter_top5_inKB.max()

def strata_boot_strict():
    f = f'{R}/an_strata_lex.csv' if os.path.exists(f'{R}/an_strata_lex.csv') else f'{R}/an_strata.csv'
    if os.path.exists(f):
        d = pd.read_csv(f).groupby(['dataset', 'method'])[['frac_inKB', 'bacc_inKB', 'bacc_outKB']].mean() * 100
        for ds in DS:
            for m in ('Ours', 'Ours (inductive)'):
                NUM[f'strata{m}{ds}gainin'] = d.loc[(ds, m), 'bacc_inKB'] - d.loc[(ds, 'Vanilla'), 'bacc_inKB']
                NUM[f'strata{m}{ds}gainout'] = d.loc[(ds, m), 'bacc_outKB'] - d.loc[(ds, 'Vanilla'), 'bacc_outKB']
            NUM[f'strata{ds}fracin'] = d.loc[(ds, 'Ours'), 'frac_inKB']
    f = f'{R}/an_bootstrap.csv'
    if os.path.exists(f):
        b = pd.read_csv(f); b = b[b.backbone.isin(BB)]
        lines = ['\\begin{tabular}{llcccc}', '\\toprule', 'Dataset & ViaPainter vs. & ' + ' & '.join(BB) + '\\\\', '\\midrule']
        for ds in DS:
            for m in ('CGPR', 'TransCLIP', 'CuPL+ZLaP', 'Ours (inductive)'):
                cells = []
                for bb in BB:
                    r = b[(b.dataset == ds) & (b.baseline == m) & (b.backbone == bb)]
                    cells.append(f"{r['mean'].iloc[0]:+.1f} [{r.lo.iloc[0]:+.1f}, {r.hi.iloc[0]:+.1f}]" if len(r) else '--')
                lines.append(f"{DSN[ds]} & {NAME.get(m, m)} & " + ' & '.join(cells) + '\\\\')
            lines.append('\\midrule')
        lines[-1] = '\\bottomrule'; lines.append('\\end{tabular}')
        open(f'{OUT}/tab_bootstrap.tex', 'w').write('\n'.join(lines))
        for m in ('CGPR', 'TransCLIP', 'CuPL+ZLaP'):
            x = b[b.baseline == m]; NUM[f'boot{m}lomin'] = x.lo.min(); NUM[f'boot{m}min'] = x['mean'].min(); NUM[f'boot{m}max'] = x['mean'].max()
    S = load('exp_heldout_lex_strict/*.csv') if glob.glob(f'{R}/exp_heldout_lex_strict/*.csv') else load('exp_heldout_strict/*.csv'); H = load('exp_heldout/*.csv')
    if len(S) and len(H):
        S = S[S.selected_by == 'bacc']; H = H[(H.selected_by == 'bacc') & H.backbone.isin(BB)]
        for ds in DS:
            for m in ('Ours', 'Ours (inductive)'):
                x = S[(S.dataset == ds) & (S.method == m)]
                if len(x): NUM[f'strict{m}{ds}'] = 100 * x.bacc.mean()
            for m in ('Ours', 'CGPR', 'TransCLIP', 'CuPL+ZLaP', 'Vanilla'):
                x = H[(H.dataset == ds) & (H.method == m)]
                if len(x): NUM[f'held{m}{ds}'] = 100 * x.bacc.mean()

def review_numbers():
    f = f'{R}/an_memorization.csv'
    if os.path.exists(f):
        r = pd.read_csv(f)
        for ds, g in r.groupby('dataset'):
            w = g.n / g.n.sum()
            NUM[f'mem{ds}npainters'] = len(g); NUM[f'mem{ds}agree'] = 100 * (g.llm_top == g.maj).mean()
            NUM[f'mem{ds}agreeimg'] = 100 * (w * (g.llm_top == g.maj)).sum(); NUM[f'mem{ds}purity'] = 100 * (w * g.purity).sum()
            NUM[f'mem{ds}mass'] = 100 * g.llm_mass_on_maj.mean()
    f = f'{R}/an_hallucination.csv'
    if os.path.exists(f):
        h = pd.read_csv(f)
        for ds, g in h.groupby('dataset'):
            NUM[f'hal{ds}verified'] = 100 * g.verified.mean(); NUM[f'hal{ds}nonperson'] = 100 * g.nonperson.mean(); NUM[f'hal{ds}n'] = len(g)
    f = f'{R}/an_perclass_lex.csv'
    if os.path.exists(f):
        d = pd.read_csv(f); CN = json.load(open(f'{R}/class_names.json'))
        for ds, cls in (('wikiart', ('Impressionism', 'Post Impressionism')), ('mp100k', ('Impressionism', 'Post-Impressionism'))):
            cn = CN[ds]; p = d[d.dataset == ds].groupby(['method', 'cls']).recall.mean().unstack(0) * 100
            for c in cls:
                i = cn.index(c); key = 'imp' if c == 'Impressionism' else 'post'
                for m, mk in (('Vanilla', 'van'), ('Ours (inductive)', 'ind'), ('Ours', 'full')): NUM[f'pc{key}{mk}{ds}'] = p.loc[i, m]
    Rv = load('exp_review/*.csv')
    if len(Rv):
        m0 = Rv.iloc[0]
        for ds, g in Rv.groupby('dataset'):
            g0 = g.iloc[0]; NUM[f'kbnodata{ds}'] = int(g0.n_nodata); NUM[f'kbclean{ds}'] = int(g0.n_clean); NUM[f'kbdrop{ds}'] = int(g0.n_kb - g0.n_clean)

def mllm_table():
    """Qwen2.5-VL-7B multiple-choice baseline scored on the same per-seed test partitions (pool) and on the held-out set."""
    import sys as _s; _s.path.insert(0, './src'); import data
    rows = {}
    for ds in DS:
        f = f'{R}/exp_mllm/{ds}_pool.npz'
        if not os.path.exists(f): continue
        z = np.load(f, allow_pickle=True); pr, lab = z['preds'], z['labels']; _, _, y, sp, _ = data.pool(ds, 'ViT-B-32_openai')
        assert (lab == y).all(); C = int(y.max()) + 1; b, t = [], []
        for sd, (v, te) in sp.items():
            p_ = pr[te]; yy = y[te]; b.append(np.mean([(p_[yy == c] == c).mean() for c in range(C)])); t.append((p_ == yy).mean())
        rows[(ds, 'pool')] = (100 * np.mean(b), 100 * np.mean(t), 100 * (pr < 0).mean())
    f = f'{R}/exp_mllm/wikiart_heldout.npz'
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); pr, y = z['preds'], z['labels']; C = int(y.max()) + 1
        rows[('wikiart', 'heldout')] = (100 * np.mean([(pr[y == c] == c).mean() for c in range(C)]), 100 * (pr == y).mean(), 100 * (pr < 0).mean())
    if not rows: return
    for (ds, sp_), (b, t, u) in rows.items(): NUM[f'mllm{ds}{sp_}bacc'] = b; NUM[f'mllm{ds}{sp_}top'] = t; NUM[f'mllm{ds}{sp_}unparsed'] = u
    M = load('exp_main/*.csv'); H = load('exp_heldout/*.csv')
    def ours(df, ds, bb, metric):
        x = df[(df.dataset == ds) & (df.backbone == bb) & (df.method == 'Ours') & (df.selected_by == metric)]
        return f'{100*x[metric].mean():.1f}' if len(x) else '--'
    Wd = _load('exp_wdstyle/*.csv'); fw = f'{R}/exp_mllm/wdstyle_pool.npz'
    if os.path.exists(fw):
        z = np.load(fw, allow_pickle=True); pr, yw = z['preds'], z['labels']; Cw = int(yw.max()) + 1; bb_, tt_ = [], []
        for sd in (42, 43, 44, 45, 46):
            te = np.load(f'{R}/exp_wdstyle/splits/seed{sd}.npz')['test']; p_ = pr[te]; yy = yw[te]
            bb_.append(np.mean([(p_[yy == c] == c).mean() for c in range(Cw)])); tt_.append((p_ == yy).mean())
        rows[('wdstyle', 'pool')] = (100 * np.mean(bb_), 100 * np.mean(tt_), 100 * (pr < 0).mean())
    lines = ['\\begin{tabular}{lcccccccc}', '\\toprule', ' & \\multicolumn{2}{c}{WikiArt} & \\multicolumn{2}{c}{MP100k} & \\multicolumn{2}{c}{WikiArt held-out} & \\multicolumn{2}{c}{WD-Style}\\\\',
             '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}', 'Method & bAcc & Top-1 & bAcc & Top-1 & bAcc & Top-1 & bAcc & Top-1\\\\', '\\midrule']
    g = lambda k, i: f'{rows[k][i]:.1f}' if k in rows else '--'
    lines.append('Qwen2.5-VL-7B (multiple choice) & ' + ' & '.join([g(('wikiart', 'pool'), 0), g(('wikiart', 'pool'), 1), g(('mp100k', 'pool'), 0), g(('mp100k', 'pool'), 1), g(('wikiart', 'heldout'), 0), g(('wikiart', 'heldout'), 1), g(('wdstyle', 'pool'), 0), g(('wdstyle', 'pool'), 1)]) + '\\\\')
    for bb in BB + ['ViT-L-14_openai', 'SO400M-SigLIP-384']:
        Wd2 = Wd.assign(dataset='wdstyle') if len(Wd) else Wd
        lines.append(f'ViaPainter ({BBNAME[bb]}) & ' + ' & '.join([ours(M, 'wikiart', bb, 'bacc'), ours(M, 'wikiart', bb, 'top1'), ours(M, 'mp100k', bb, 'bacc'), ours(M, 'mp100k', bb, 'top1'), ours(H, 'wikiart', bb, 'bacc'), ours(H, 'wikiart', bb, 'top1'), ours(Wd2, 'wdstyle', bb, 'bacc'), ours(Wd2, 'wdstyle', bb, 'top1')]) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_mllm.tex', 'w').write('\n'.join(lines))

APP_REFS = ['Vanilla', 'CGPR', 'ZLaP', 'TransCLIP', 'StatA', 'CuPL+ZLaP', 'CHiLS']   # = every reference of Table 3 (tab_paired)
def stats_appendix(df, ratio=None):
    """Per (dataset, backbone): mean Delta, NB-corrected 95% CI and Holm-adjusted p for ViaPainter vs CGPR, TransCLIP and
    CuPL+ZLaP (bAcc). Correction ratio n_test/n_val per dataset from the actual partition sizes."""
    import sys as _s; _s.path.insert(0, './src'); import data
    given = ratio; ratio = {}
    for ds in DS:
        if given: ratio[ds] = given[ds]; NUM[f'ratio{ds}'] = ratio[ds][0] / ratio[ds][1]; continue
        _, _, y, sp, _ = data.pool(ds, 'ViT-B-32_openai'); ratio[ds] = (np.mean([len(t) for v, t in sp.values()]), np.mean([len(v) for v, t in sp.values()]))
        NUM[f'ratio{ds}'] = ratio[ds][0] / ratio[ds][1]
    lines = ['\\begin{tabular}{llcccccc}', '\\toprule', ' & & \\multicolumn{3}{c}{bAcc} & \\multicolumn{3}{c}{Top-1}\\\\',
             '\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}', 'ViaPainter vs. & Pair & Mean $\\Delta$ & 95\\% CI & Holm $p$ & Mean $\\Delta$ & 95\\% CI & Holm $p$\\\\', '\\midrule']
    for ref in APP_REFS:
        cols = {}
        for metric in ('bacc', 'top1'):
            d0 = df[df.selected_by == metric]
            o = d0[d0.method == 'Ours'].set_index(['dataset', 'backbone', 'seed'])[metric]; x = d0[d0.method == ref].set_index(['dataset', 'backbone', 'seed'])[metric]
            dd = (o - x).dropna(); res = []
            for (ds, b), g in dd.groupby(level=[0, 1]): res.append((ds, b) + nb_ci(g.values, *ratio[ds]))
            cols[metric] = (res, holm([r_[4] for r_ in res]))
        for k, (rb, pb, rt, pt) in enumerate(zip(cols['bacc'][0], cols['bacc'][1], cols['top1'][0], cols['top1'][1])):
            assert rb[:2] == rt[:2]
            cell = lambda r_, pa: f"{100*r_[2]:+.1f} & [{100*(r_[2]-r_[3]):+.1f}, {100*(r_[2]+r_[3]):+.1f}] & {pa:.1e}"
            lines.append(f"{NAME.get(ref, ref) if k == 0 else ''} & {DSN[rb[0]]} {rb[1]} & {cell(rb, pb)} & {cell(rt, pt)}\\\\")
        lines.append('\\midrule')
    lines[-1] = '\\bottomrule'; lines.append('\\end{tabular}')
    open(f'{OUT}/tab_stats_supp.tex', 'w').write('\n'.join(lines))   # full listing with CIs -> supplementary PDF
    cap = ('\\caption{Per-pair paired statistics for every comparison of Table~3 of the main paper (points; mean difference ViaPainter $-$ baseline over the five '
           'artist-disjoint seeds, 95\\% interval of the corrected resampled $t$ statistic of Nadeau and Bengio with $J=5$ and the correction ratio '
           '$n_{\\mathrm{te}}/n_{\\mathrm{va}}$ of Section~IV-E, and Holm-adjusted $p$ over the eight (dataset, backbone) pairs of each comparison and metric).}\\\\\n')
    open(f'{OUT}/tab_stats_supp_long.tex', 'w').write('\n'.join(lines).replace('\\begin{tabular}', '\\begin{longtable}').replace('\\end{tabular}', '\\end{longtable}').replace('\\toprule', cap + '\\toprule', 1))
    # compact appendix version: rows = pairs, columns = baselines, cell = mean Delta (Holm p), one block per metric
    SH = {'CuPL+ZLaP': 'CuPL+e+ZLaP'}
    comp = ['\\begin{tabular}{l' + 'c' * len(APP_REFS) + '}', '\\toprule', 'Pair & ' + ' & '.join(SH.get(r, r) for r in APP_REFS) + '\\\\']
    for metric, mname in (('bacc', 'bAcc'), ('top1', 'Top-1')):
        comp += ['\\midrule', f'\\multicolumn{{{len(APP_REFS)+1}}}{{l}}{{\\emph{{{mname}}}}}\\\\']
        table = {}
        for ref in APP_REFS:
            d0 = df[df.selected_by == metric]
            o = d0[d0.method == 'Ours'].set_index(['dataset', 'backbone', 'seed'])[metric]; x = d0[d0.method == ref].set_index(['dataset', 'backbone', 'seed'])[metric]
            dd = (o - x).dropna(); res = [(ds, b) + nb_ci(g.values, *ratio[ds]) for (ds, b), g in dd.groupby(level=[0, 1])]
            for r_, pa in zip(res, holm([r_[4] for r_ in res])): table[(r_[0], r_[1], ref)] = (r_[2], pa)
        for ds in DS:
            for b in BB:
                comp.append(f'{DSN[ds]} {b} & ' + ' & '.join(f"{100*table[(ds, b, r)][0]:+.1f} ({table[(ds, b, r)][1]:.0e})" for r in APP_REFS) + '\\\\')
    comp += ['\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/tab_stats_appendix.tex', 'w').write('\n'.join(comp))

def llm_cost_table():
    """Round-2 review: exact model IDs, calls, tokens, list-price API cost and API time per knowledge base (an_llm_cost.py)."""
    f = f'{R}/an_llm_cost.csv'
    if not os.path.exists(f): return
    c = pd.read_csv(f); MID = {'claude-sonnet-5': '\\texttt{claude-sonnet-5}', 'claude-haiku-4-5-20251001': '\\texttt{claude-haiku-4-5-20251001}', 'claude-opus-5-5': '\\texttt{claude-opus-5-5}'}
    lines = ['\\begin{tabular}{llrrrrr}', '\\toprule', 'Knowledge base & Model ID & Calls & In (k tok.) & Out (k tok.) & Cost (USD) & API min\\\\', '\\midrule']
    for _, r in c.iterrows():
        lines.append(f"{r.kb} & {MID.get(r.models, r.models)} & {r.calls} & {r.input_tokens/1e3:.0f} & {r.output_tokens/1e3:.0f} & {r.cost_usd:.2f} & {r.api_minutes:.0f}\\\\")
    lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_llmcost.tex', 'w').write('\n'.join(lines))
    for _, r in c.iterrows():
        k = {'WikiArt KB': 'WA', 'MP100k KB': 'MP'}.get(r.kb)
        if k: NUM[f'llmcost{k}'] = f'{r.cost_usd:.2f}'; NUM[f'llmmin{k}'] = f'{r.api_minutes:.0f}'; NUM[f'llmcalls{k}'] = int(r.calls)
    NUM['llmcosttotal'] = f'{c.cost_usd.sum():.2f}'; NUM['llmcallstotal'] = int(c.calls.sum()); NUM['llmerrors'] = int(c.errors.sum()); NUM['llmretries'] = 18   # 'retry' lines in logs/gen_*.log, r4_semart_assets.log, opus_kb.log, wdstyle_assets.log (all calls eventually succeeded)

def caption_audit():
    """Round-2 review: style-name vs painter-name mentions in DataComp-small alt-text (an_caption_freq.py)."""
    f = f'{R}/an_caption_freq.csv'
    if not os.path.exists(f): return
    t = json.load(open(f'{R}/an_caption_freq.json')); x = pd.read_csv(f)
    NUM['capn'] = f"{t['n']/1e6:.1f}"; NUM['capart'] = f"{t['art']/1e3:.0f}"; NUM['capstyle'] = t['style']; NUM['cappainter'] = t['painter']
    NUM['capstyleart'] = t['style_art']; NUM['cappainterart'] = t['painter_art']; NUM['cappaintersmentioned'] = t['painters_with_mention']; NUM['capentities'] = t['n_painter_entities']
    NUM['capprec'] = 86   # 43 of 50 randomly sampled painter matches refer to the KB artist (manual check of results/an_caption_freq_sample.json)
    for d in DS:
        g = x[x.dataset == d]; NUM[f'capwonart{d}'] = int((g.painter_mentions_art > g.style_captions_art).sum()); NUM[f'capwon{d}'] = int((g.painter_mentions_sum > g.style_captions).sum()); NUM[f'capn{d}'] = len(g)

def em_ablation():
    """Round-2 review (R1 1.2): prior estimate of the prior-aware Sinkhorn target (exp_em.py)."""
    E = _load('exp_em/*.csv')
    if not len(E): return
    E['sk'] = E.cfg.map(lambda c: json.loads(c)[3]); p = E.pivot_table(index=['dataset', 'backbone', 'seed'], columns='variant', values='bacc')
    for d in DS:
        NUM[f'emdelta{d}'] = f"{100*(p.loc[d, 'EM, uniform source'] - p.loc[d, 'mean prediction']).mean():+.1f}"
    NUM['emsel'] = int(((E.variant == 'EM, uniform source') & (E.sk == 2)).sum()); NUM['meansel'] = int(((E.variant == 'mean prediction') & (E.sk == 2)).sum())
    NUM['emruns'] = int((E.variant == 'mean prediction').sum())

def _confirm_side_by_side():
    Cf = load('exp_confirm/*.csv')
    if not len(Cf) or Cf.dataset.nunique() < 2: return
    Cf = Cf.assign(method=Cf.method.replace({'Ours (strict KB)': 'Ours (strict KB, dataset)'}))
    extra = ['Ours-KB+TransCLIP', 'Ours-KB+StatA', 'Ours (strict KB, dataset)']
    saved = list(TRA); TRA.extend(extra)
    try: main_table(Cf.assign(method=Cf.method), 'bacc', 'tab_confirm.tex', 'bAcc', prefix='confirm')
    finally: TRA[:] = saved

def confirm_tables():
    _confirm_side_by_side()
    """Round-2 review (R2 2.5): confirmatory protocol inside the never-inspected training partitions (exp_confirm.py)."""
    Cf = load('exp_confirm/*.csv')
    if not len(Cf): return
    Cf = Cf.assign(method=Cf.method.replace({'Ours (strict KB)': 'Ours (strict KB, dataset)'}))
    meth = IND + TRA + ['Ours-KB+TransCLIP', 'Ours-KB+StatA', 'Ours (strict KB, dataset)']
    base = ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'CHiLS', 'kNN-SP', 'ZLaP', 'DCLIP+ZLaP', 'CuPL+ZLaP', 'CGPR', 'TransCLIP', 'StatA']
    for d in DS:
        c = Cf[(Cf.dataset == d) & (Cf.selected_by == 'bacc')]
        if not len(c): continue
        simple_table(c, [m for m in meth if m in set(c.method)], BB, 'backbone', f'tab_confirm_{d}')   # (macros only; the paper uses tab_confirm)
        NUM[f'confirmsplit{d}'] = f"{c.n_val.mean()/1e3:.1f}k/{c.n_test.mean()/1e3:.1f}k"
        mb = c[c.method.isin(base)].groupby('method').bacc.mean().idxmax(); NUM[f'confirmbest{d}'] = NAME.get(mb, mb)
        o = c[c.method == 'Ours'].set_index(['backbone', 'seed']).bacc
        for ref, tag in (('CGPR', 'CGPR'), (mb, 'best')):
            x = c[c.method == ref].set_index(['backbone', 'seed']).bacc; dd = (o - x).dropna()
            res = [nb_ci(g.values, c.n_test.mean(), c.n_val.mean()) for _, g in dd.groupby(level=0)]
            NUM[f'confirm{tag}delta{d}'] = 100 * dd.mean(); NUM[f'confirm{tag}won{d}'] = int((dd > 0).sum()); NUM[f'confirm{tag}n{d}'] = len(dd)
            NUM[f'confirm{tag}sig{d}'] = int((holm([r_[2] for r_ in res]) < 0.05).sum()); NUM[f'confirm{tag}pairs{d}'] = len(res)
        Md = load('exp_main/*.csv'); Md = Md[(Md.selected_by == 'bacc') & Md.backbone.isin(BB) & (Md.dataset == d)]
        NUM[f'devCGPRdelta{d}'] = f"{100 * (Md[Md.method == 'Ours'].bacc.mean() - Md[Md.method == 'CGPR'].bacc.mean()):.1f}"

def nolabel_stats():
    """Round-2 review (R2 2.6): the fixed label-free configuration vs every label-tuned baseline of Table 3, same splits."""
    M = load('exp_main/*.csv')
    if not len(M) or 'Ours (no labels)' not in set(M.method): return
    M = M[(M.selected_by == 'bacc') & M.backbone.isin(BB)]; o = M[M.method == 'Ours (no labels)'].set_index(['dataset', 'backbone', 'seed']).bacc
    won = n = 0; worst = 1e9
    for ref in APP_REFS:
        x = M[M.method == ref].set_index(['dataset', 'backbone', 'seed']).bacc; dd = (o - x).dropna(); won += int((dd > 0).sum()); n += len(dd)
        worst = min(worst, dd.groupby(level=[0, 1]).mean().min())
        NUM[f'nolabelvs{ref}'] = 100 * dd.mean()
    NUM['nolabelwon'] = won; NUM['nolabeln'] = n; NUM['nolabelworstpair'] = 100 * worst
    fu = M[M.method == 'Ours'].set_index(['dataset', 'backbone', 'seed']).bacc
    for d in DS: NUM[f'nolabelgap{d}'] = 100 * (fu - o).loc[d].mean()

def confirm(large=False):
    """Confirmatory protocol (tuning and testing inside the untouched training partitions); four base VLMs, or the two larger ones."""
    if not large: return load('exp_confirm/*.csv')
    d = [_load(f'{t}/*.csv') for t in ('exp_confirm_large', 'exp_confirm_large_grid')]; d = [x for x in d if len(x)]
    return pd.concat(d, ignore_index=True) if d else pd.DataFrame()

def primary_tables():
    """Table 1, Table 2 and the per-pair statistics on the confirmatory protocol (macros cf*, cfvs*)."""
    C = confirm(); sz = {d: (C[C.dataset == d].n_test.mean(), C[C.dataset == d].n_val.mean()) for d in DS}
    for d in DS:
        u = C[C.dataset == d][['seed', 'n_val', 'n_test']].drop_duplicates()
        for k in ('n_val', 'n_test'): NUM[f'cf{k}min{d}'] = int(u[k].min()); NUM[f'cf{k}max{d}'] = int(u[k].max())
    saved = list(TRA); TRA.append('Ours (strict KB)')
    try:
        main_table(C, 'bacc', 'tab_main_bacc.tex', 'bAcc', prefix='cf'); main_table(C, 'top1', 'tab_main_top1.tex', 'Top-1', prefix='cf')
        main_table_with_top1(C, 'tab_main_bacc.tex', 'tab_main.tex')
    finally: TRA[:] = saved
    paired_table(C, APP_REFS, 'tab_paired.tex', prefix='cf', sizes=({d: sz[d][0] for d in DS}, {d: sz[d][1] for d in DS})); stats_appendix(C, sz)
    B = C[C.selected_by == 'bacc']; o = B[B.method == 'Ours (no labels)'].set_index(['dataset', 'backbone', 'seed']).bacc; won = n = 0
    for r in APP_REFS:
        dd = (o - B[B.method == r].set_index(['dataset', 'backbone', 'seed']).bacc).dropna(); won += int((dd > 0).sum()); n += len(dd)
    NUM['cfnolabelwon'] = won; NUM['cfnolabeln'] = n; fu = B[B.method == 'Ours'].set_index(['dataset', 'backbone', 'seed']).bacc
    for d in DS: NUM[f'cfnolabelgap{d}'] = 100 * (fu - o).loc[d].mean(); NUM[f'cfgain{d}'] = NUM[f'cfbaccOurs{d}'] - NUM[f'cfbaccCGPR{d}']
    g = pd.read_csv(f'{R}/an_grid_summary.csv').set_index('setting')
    for d in DS:
        for m, k in (('TransCLIP', 'TransCLIP'), ('StatA', 'StatA')): NUM[f'cfdefault{k}{d}'] = float(g.loc[f'confirmatory {d}', m]); NUM[f'devdefault{k}{d}'] = float(g.loc[f'development {d}', m])

def overlap_numbers():
    """R2-5: MP100k confirmatory images of the painters outside / inside the test partitions inspected during development."""
    f = f'{R}/an_mp100k_painter_groups.csv'
    if not os.path.exists(f): return
    g = pd.read_csv(f)
    for grp, k in (('not inspected', 'new'), ('inspected', 'old')):
        x = g[g.setting == grp]; NUM[f'ov{k}painters'] = int(x.painters.iloc[0]); NUM[f'ov{k}images'] = int(x.images.iloc[0])
        for m in ('CGPR', 'CuPL+ZLaP'):
            y = x[x.baseline == m]; NUM[f'ov{k}{m}'] = 100 * y['diff'].mean() / 100; NUM[f'ov{k}{m}min'] = float(y['diff'].min()); NUM[f'ov{k}{m}max'] = float(y['diff'].max())
            NUM[f'ov{k}{m}abovezero'] = int((y.lo > 0).sum())

def combined_eval_table():
    """Evaluations beyond the primary protocol on independent data (mean bAcc over backbones and seeds)."""
    def mean_by(df, key=None):
        df = df[df.selected_by == 'bacc'] if 'selected_by' in df else df
        return (df.groupby(['method'] + ([key] if key else [])).bacc.mean() * 100)
    H = load('exp_heldout/*.csv'); H = H[H.backbone.isin(BB)]; Hs = _load('exp_heldout_lex_strict/*.csv') if glob.glob(f'{R}/exp_heldout_lex_strict/*.csv') else _load('exp_heldout_strict/*.csv'); Hs = Hs[(Hs.method == 'Ours') & (Hs.selected_by == 'bacc')].assign(method='Ours (strict KB)')
    W = load('exp_wdstyle/*.csv'); S = load('exp_semart/*.csv'); L = confirm(large=True)
    H_ = mean_by(pd.concat([H, Hs]), 'dataset')
    cols = [('Held-out', 'WikiArt', H_.xs('wikiart', level=1)), ('Held-out', 'MP100k', H_.xs('mp100k', level=1)), ('WD-Style', '6 VLMs', mean_by(W)),
            ('SemArt', 'school', mean_by(S, 'task').xs('school', level=1)), ('SemArt', 'period', mean_by(S, 'task').xs('period', level=1))]
    for d in DS:
        ok = len(L) and len(L[(L.dataset == d) & (L.selected_by == 'bacc')].groupby('backbone').size()) == 2
        cols.append(('Larger VLMs', DSN[d], mean_by(L[L.dataset == d]) if ok else pd.Series(dtype=float)))
    rows = IND + [m for m in TRA if m not in ('Ours', 'Ours (no labels)')] + ['Ours', 'Ours (no labels)', 'Ours (strict KB)']
    best = [max(c[2].get(m, -1) for m in rows) for c in cols]
    L_ = ['\\begin{tabular}{l' + 'c' * len(cols) + '}', '\\toprule', ' & \\multicolumn{2}{c}{Held-out} & WD-Style & \\multicolumn{2}{c}{SemArt} & \\multicolumn{2}{c}{Larger VLMs}\\\\',
          '\\cmidrule(lr){2-3}\\cmidrule(lr){4-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}', 'Method & WikiArt & MP100k & Style & School & Period & WikiArt & MP100k\\\\', '\\midrule']
    for m in rows:
        if m in ('kNN-SP', 'Ours'): L_.append('\\midrule')
        cells = []
        for (g, sub, ser), b in zip(cols, best):
            v = ser.get(m); cells.append('--' if v is None or v != v else (f'\\textbf{{{v:.1f}}}' if abs(v - b) < 1e-9 else f'{v:.1f}'))
        L_.append(NAME.get(m, m) + ' & ' + ' & '.join(cells) + '\\\\')
    L_ += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_evals.tex', 'w').write('\n'.join(L_))
    for g, sub, ser in cols:
        for m in rows:
            if m in ser.index: NUM[f'ev{g}{sub}{m}'] = ser[m]
        b = ser[[m for m in ser.index if not m.startswith('Ours')]]
        if len(b): NUM[f'ev{g}{sub}best'] = float(b.max()); NUM[f'ev{g}{sub}bestname'] = NAME.get(b.idxmax(), b.idxmax())

MLLM = [('llava-ov-7b', 'LLaVA-OneVision-7B', '8.0B'), ('qwen2.5-vl-7b', 'Qwen2.5-VL-7B', '8.3B'), ('qwen3-vl-32b', 'Qwen3-VL-32B', '33.4B'), ('internvl3-38b', 'InternVL3-38B', '38.4B')]
def mllm_direct_table():
    """R1-2: open multimodal LLMs asked directly for the style, scored on the confirmatory test partitions and on WD-Style."""
    def score(p, y, C): return 100 * np.mean([(p[y == c] == c).mean() for c in range(C)]), 100 * (p == y).mean()
    SD = (42, 43, 44, 45, 46); L_ = ['\\begin{tabular}{lrcccccc}', '\\toprule', ' & & \\multicolumn{2}{c}{WikiArt} & \\multicolumn{2}{c}{MP100k} & \\multicolumn{2}{c}{WD-Style}\\\\',
          '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}', 'Model & Param. & bAcc & Top-1 & bAcc & Top-1 & bAcc & Top-1\\\\', '\\midrule']
    for short, name, par in MLLM:
        cells = []
        for d, st in (('wikiart', 'wikiart_heldout'), ('mp100k', 'mp100k_heldout'), ('wdstyle', 'wdstyle_pool')):
            f = f'{R}/exp_mllm/{short}/{st}.npz'
            if not os.path.exists(f): cells += ['--', '--']; continue
            z = np.load(f, allow_pickle=True); p, y = z['preds'], z['labels']; C = int(y.max()) + 1; v = []
            for s in SD:
                t = np.load(f'{R}/exp_wdstyle/splits/seed{s}.npz' if d == 'wdstyle' else f'{R}/exp_confirm/splits/{d}_seed{s}.npz')['test']; v.append(score(p[t], y[t], C))
            b, t1 = np.mean(v, 0); cells += [f'{b:.1f}', f'{t1:.1f}']; NUM[f'ml{short}{d}bacc'] = b; NUM[f'ml{short}{d}top'] = t1; NUM[f'ml{short}{d}unparsed'] = 100 * (p < 0).mean()
        L_.append(f'{name} & {par} & ' + ' & '.join(cells) + '\\\\')
    C, Lg, W = confirm(), confirm(large=True), load('exp_wdstyle/*.csv'); L_.append('\\midrule')
    def ours(df, d, bb, met, m='Ours'):
        x = df[(df.method == m) & (df.selected_by == met) & df.backbone.isin(bb)] if len(df) else df
        if d and len(x): x = x[x.dataset == d]
        return 100 * x[met].mean() if len(x) else float('nan')
    SO = ['SO400M-SigLIP-384', 'SigLIP SO400M']
    for name, par, bb, k, m in (('ViaPainter (inductive), CLIP B/32', '0.15B', ['CLIP'], 'clipind', 'Ours (inductive)'), ('ViaPainter, CLIP B/32', '0.15B', ['CLIP'], 'clip', 'Ours'),
                                ('ViaPainter (inductive), SigLIP SO400M', '0.88B', SO, 'soind', 'Ours (inductive)'), ('ViaPainter, SigLIP SO400M', '0.88B', SO, 'so', 'Ours')):
        cells = []
        for d, df in (('wikiart', C if k[:4] == 'clip' else Lg), ('mp100k', C if k[:4] == 'clip' else Lg), ('wdstyle', W)):
            for met in ('bacc', 'top1'): v = ours(df, None if d == 'wdstyle' else d, bb, met, m); cells.append(f'{v:.1f}' if v == v else '--'); NUM[f'mlours{k}{d}{met}'] = v
        L_.append(f'{name} & {par} & ' + ' & '.join(cells) + '\\\\')
    NUM['mlsomargin'] = min(NUM[f'mlours{k}{d}bacc'] - max(NUM.get(f'ml{m[0]}{d}bacc', 0) for m in MLLM) for k in ('so', 'soind') for d in ('wikiart', 'mp100k', 'wdstyle'))
    # InternVL3: up to 12 tiles (authors' default) against one tile on the same random 2,000 images per set
    D12 = []
    for d, st in (('wikiart', 'wikiart_heldout'), ('mp100k', 'mp100k_heldout'), ('wdstyle', 'wdstyle_pool')):
        f = f'{R}/exp_mllm/internvl3-38b_tiles12/{st}_n2000.npz'
        if not os.path.exists(f): continue
        z = np.load(f, allow_pickle=True); y, i = z['labels'], z['idx']; o = np.load(f'{R}/exp_mllm/internvl3-38b/{st}.npz', allow_pickle=True); assert (o['labels'][i] == y).all()
        C_ = int(o['labels'].max()) + 1; D12.append(NUM.setdefault(f'mltiles{d}', score(z['preds'], y, C_)[0] - score(o['preds'][i], y, C_)[0]))
    if D12: NUM['mltilesmin'], NUM['mltilesmax'] = min(D12), max(D12)
    L_ += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_mllm.tex', 'w').write('\n'.join(L_))

def main_table_with_top1(df, src='tab_dev_bacc.tex', dst='tab_dev.tex'):
    """Table 2 = bAcc per (dataset, backbone) + Top-1 mean per dataset (Top-1-selected)."""
    t = open(f'{OUT}/{src}').read().split('\n')
    d1 = df[(df.selected_by == 'top1')]; tm = d1.groupby(['method', 'dataset']).top1.mean() * 100
    inv = {v: k for k, v in NAME.items()}; shown = {l.split(' & ')[0] for l in t}
    out = []
    for line in t:
        if line.startswith('\\begin{tabular}'): line = line.replace('c}', 'c|cc}') if False else line[:-1] + 'cc}'
        elif line.startswith(' & \\multicolumn{5}{c}{WikiArt}'): line = line.replace('\\\\', ' & \\multicolumn{2}{c}{Top-1 mean}\\\\')
        elif line.startswith('\\cmidrule(lr){2-6}'): line = line + '\\cmidrule(lr){12-13}'
        elif line.startswith('Method &'): line = line.replace('\\\\', ' & WikiArt & MP100k\\\\')
        elif line.startswith('\\multicolumn{11}'): line = line.replace('\\multicolumn{11}', '\\multicolumn{13}')
        elif line.endswith('\\\\') and ' & ' in line:
            name = line.split(' & ')[0]; m = inv.get(name, name)
            if (m, 'wikiart') in tm.index:
                grp = IND if m in IND else [x for x in tm.index.get_level_values(0).unique() if NAME.get(x, x) in shown and x not in IND]   # best of the group, as in the bAcc columns
                bw, bm = (max(tm[(x, d_)] for x in grp if (x, d_) in tm.index) for d_ in DS)
                f = lambda v, b: f'\\textbf{{{v:.1f}}}' if abs(v - b) < 1e-9 else f'{v:.1f}'
                line = line[:-2] + f" & {f(tm[(m, 'wikiart')], bw)} & {f(tm[(m, 'mp100k')], bm)}\\\\"
        out.append(line)
    open(f'{OUT}/{dst}', 'w').write('\n'.join(out))

def round3_numbers():
    """Round-3 review: removal audit, fusion rule, confirmatory uncertainty, WD-Style label audit, non-Claude KB."""
    import json as _j
    for d in DS:
        f = sorted(glob.glob(f'{R}/exp_removal_audit/{d}_*_audit.json'))
        if f:
            a = _j.load(open(f[0])); NUM['auditartists'] = a['dataset_artists']; NUM['auditresolved'] = a['artists_resolved']
            NUM[f'auditqid{d}'] = a['removed_by_qid']; NUM[f'auditstr{d}'] = a['removed_by_string_only']; NUM[f'auditkept{d}'] = a['kb_after_entity_removal']
            NUM[f'auditresid{d}'] = a['kb_after_entity_removal'] - a['kb_after_lexical']; NUM[f'auditlexkept{d}'] = a['kb_after_lexical']; NUM[f'auditsurkept{d}'] = a['kb_after_surname']
            NUM[f'auditsur{d}'] = a['kb_after_lexical'] - a['kb_after_surname']
    Au = _load('exp_removal_audit/*.csv')
    if len(Au):
        g = Au[Au.backbone.isin(BB)].groupby(['dataset', 'variant', 'mode']).bacc.mean() * 100
        for d in DS:
            for v, k in (('entity removal (paper)', 'old'), ('entity + lexical removal', 'lex'), ('entity + lexical + surname removal', 'sur')):
                for mode in ('full', 'ind'):
                    if (d, v, mode) in g.index: NUM[f'audit{k}{mode}{d}'] = g[(d, v, mode)]
    Mm = load('exp_main/*.csv'); Mm = Mm[(Mm.selected_by == 'bacc') & Mm.backbone.isin(BB)]
    for d in DS:
        cg = 100 * Mm[(Mm.dataset == d) & (Mm.method == 'CGPR')].bacc.mean()
        best = 100 * Mm[(Mm.dataset == d) & ~Mm.method.str.startswith('Ours')].groupby('method').bacc.mean().max()
        for k in ('lex', 'sur'):
            if f'audit{k}full{d}' in NUM: NUM[f'audit{k}gain{d}'] = NUM[f'audit{k}full{d}'] - cg; NUM[f'audit{k}vsbest{d}'] = NUM[f'audit{k}full{d}'] - best
    Fu = _load('exp_fusion/*.csv')
    if len(Fu):
        g = Fu.groupby(['dataset', 'variant', 'mode']).bacc.mean() * 100
        for d in DS:
            for v, k in (('geometric (paper)', 'geo'), ('arithmetic', 'ari'), ('max', 'max')):
                for mode in ('full', 'ind'):
                    if (d, v, mode) in g.index: NUM[f'fus{k}{mode}{d}'] = g[(d, v, mode)]
    Bx = _load('exp_boot_ext/*[!s].csv'); Br = _load('exp_boot_ext/*_runs.csv')
    if len(Bx) and len(Br):
        NMS = {'confirm-wikiart': 'Confirmatory, WikiArt', 'confirm-mp100k': 'Confirmatory, MP100k', 'wdstyle': 'WD-Style', 'semart-school': 'SemArt school', 'semart-period': 'SemArt period'}
        lines = ['\\begin{tabular}{llcccc}', '\\toprule', 'Setting & vs. & Mean $\\Delta$ & $\\Delta$ range & Min.\\ lower & Runs won\\\\', '\\midrule']
        for st in NMS:
            x = Bx[Bx.setting == st]
            if not len(x): continue
            for role in ('CGPR', 'strongest'):
                y = x[x.role == role]
                if not len(y): continue
                base = y.baseline.iloc[0]; r = Br[Br.setting == st].pivot_table(index=['backbone', 'seed'], columns='method', values='bacc')
                won = int((r['Ours'] > r[base]).sum()); n = int(r[['Ours', base]].dropna().shape[0])
                lines.append(f"{NMS[st] if role == 'CGPR' or 'CGPR' not in set(x.role) else ''} & {NAME.get(base, base)} & {y['mean'].mean():+.1f} & [{y['mean'].min():+.1f}, {y['mean'].max():+.1f}] & {y.lo.min():+.1f} & {won}/{n}\\\\")
                NUM[f'bx{st}{role}lo'] = y.lo.min(); NUM[f'bx{st}{role}won'] = won; NUM[f'bx{st}{role}n'] = n
            lines.append('\\midrule')
        lines[-1] = '\\bottomrule'; lines.append('\\end{tabular}'); open(f'{OUT}/tab_bootext.tex', 'w').write('\n'.join(lines))
        NUM['bxminlo'] = Bx.lo.min(); NUM['bxallwon'] = int(sum(NUM[k] for k in NUM if k.startswith('bx') and k.endswith('won'))); NUM['bxalln'] = int(sum(NUM[k] for k in NUM if k.startswith('bx') and k.endswith('n') and not k.endswith('won')))
    f = f'{R}/an_wdstyle_audit.json'
    if os.path.exists(f):
        a = _j.load(open(f)); NUM['wdauditperiod'] = 100 * a['within_period']; NUM['wdauditdated'] = a['dated']; NUM['wdauditcreator'] = 100 * a['creator_agree']
        NUM['wdauditcreatorn'] = a['creators_with_movement']
    Q = _load('exp_kb_otherllm/*.csv')
    if len(Q):
        g = Q.groupby(['dataset', 'variant', 'mode']).bacc.mean() * 100
        for d in DS:
            for v, k in (('Qwen2.5-7B-Instruct draw', 'qwen'), ('Claude Sonnet 5 draw (d0)', 'son')):
                for mode in ('full', 'ind'):
                    if (d, v, mode) in g.index: NUM[f'kb{k}{mode}{d}'] = g[(d, v, mode)]
            x = Q[(Q.dataset == d) & (Q.variant == 'Qwen2.5-7B-Instruct draw')]
            if len(x): NUM[f'kbqwenent{d}'] = int(x.kb_entities.iloc[0]); NUM[f'kbqwenres{d}'] = 100 * x.kb_resolved.iloc[0]
            x = Q[(Q.dataset == d) & (Q.variant == 'Claude Sonnet 5 draw (d0)')]
            if len(x): NUM[f'kbsonent{d}'] = int(x.kb_entities.iloc[0])

def wdstyle_stats_table():
    """WD-Style composition: paintings and creators per class, two side-by-side column blocks (data_wdstyle/meta.csv)."""
    d = pd.read_csv('./data_wdstyle/meta.csv')
    g = d.groupby('style').agg(p=('qid', 'size'), c=('creator', 'nunique')).sort_values('p', ascending=False)
    rows = [(k, f'{int(r.p)}', f'{int(r.c)}') for k, r in g.iterrows()] + [('Total', f'{len(d):,}'.replace(',', '{,}'), f'{d.creator.nunique()}')]
    h = (len(rows) + 1) // 2; left, right = rows[:h], rows[h:] + [('', '', '')] * (2 * h - len(rows))
    L = ['\\begin{tabular}{lrr@{\\hspace{10pt}}lrr}', '\\toprule', 'Style & Paint. & Creat. & Style & Paint. & Creat.\\\\', '\\midrule']
    L += [' & '.join(a + b) + '\\\\' for a, b in zip(left, right)]
    L += ['\\bottomrule', '\\end{tabular}']
    open(f'{OUT}/tab_wdstats.tex', 'w').write('\n'.join(L))

def revision_tables():
    f = f'{R}/entity_kb_stats.csv'
    if os.path.exists(f):
        e = pd.read_csv(f); e = e[e.bank.str.endswith('ViT-B-32_openai')]
        for _, r in e.iterrows():
            d = r.bank.split('_')[0].replace('semart-', 'semart')
            NUM[f'ent{d}names'] = int(r.n_names); NUM[f'ent{d}entities'] = int(r.n_entities); NUM[f'ent{d}merged'] = int(r.n_merged_entities)
            NUM[f'ent{d}maxalias'] = int(r.max_aliases); NUM[f'ent{d}namesmerged'] = int(r.names_in_merged)
    try:
        E = json.load(open('./assets/wikidata/entities.json')); art = json.load(open(f'{R}/all_dataset_artists.json'))
        NUM['entartistsresolved'] = 100 * np.mean([bool(E.get(a, {}).get('qid')) for a in art]); NUM['entartists'] = len(art)
    except Exception: pass
    f = f'{R}/an_kb_factual.csv'
    if os.path.exists(f):
        for _, r in pd.read_csv(f).iterrows():
            for k in ('agree', 'mass', 'chance', 'resolved', 'nonperson'): NUM[f'fact{r.dataset}{k}'] = float(r[k])
            NUM[f'fact{r.dataset}withmov'] = int(r.with_movement)
    Mm = load('exp_main/*.csv'); Mm = Mm[Mm.selected_by == 'bacc']; g = Mm.groupby(['dataset', 'backbone', 'method']).bacc.mean().unstack() * 100
    for lab, sel in (('base', g.index.get_level_values(1).isin(BB)), ('large', ~g.index.get_level_values(1).isin(BB))):
        gm = g[sel].groupby(level=0).mean()
        for ds in DS:
            if ds in gm.index: NUM[f'{lab}gain{ds}'] = gm.loc[ds, 'Ours'] - gm.loc[ds, 'Vanilla']
    O, Nw = _load('exp_main/*.csv'), _load('exp_main_v2/*.csv')
    if len(O) and len(Nw):
        for d in DS:
            o = O[(O.dataset == d) & (O.method == 'Ours') & (O.selected_by == 'bacc') & O.backbone.isin(BB)].bacc.mean()
            n = Nw[(Nw.dataset == d) & (Nw.method == 'Ours') & (Nw.selected_by == 'bacc') & Nw.backbone.isin(BB)].bacc.mean()
            if n == n: NUM[f'aliasdiff{d}'] = f'{100*(n-o):+.1f}'; NUM[f'stringlevel{d}'] = 100 * o
    W = load('exp_wdstyle/*.csv')
    if len(W):
        W = W[W.selected_by == 'bacc']; meth = [m for m in IND + TRA + ['Ours-KB+TransCLIP', 'Ours-KB+StatA', 'Ours (inductive, strict KB)', 'Ours (strict KB)'] if m in set(W.method)]
        NAME.update({'Ours (inductive, strict KB)': 'ViaPainter (inductive), creators removed'})
        cols = [b for b in BB + BBL if (BBNAME[b] in set(W.backbone)) or (b in set(W.backbone))]
        W = W.assign(backbone=W.backbone.map(lambda b: {'CLIP': 'CLIP', 'MetaCLIP': 'MetaCLIP', 'EVA02': 'EVA02', 'SigLIP': 'SigLIP'}.get(b, b)))
        simple_table(W, meth, cols, 'backbone', 'tab_wdstyle')
        NUM['wdgainVanilla'] = NUM['tab_wdstyleOurs'] - NUM['tab_wdstyleVanilla']
    f = f'{R}/exp_mllm/wdstyle_pool.npz'
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True); pr, y = z['preds'], z['labels']; C = int(y.max()) + 1; b = []; t = []
        for sd in (42, 43, 44, 45, 46):
            te = np.load(f'{R}/exp_wdstyle/splits/seed{sd}.npz')['test']; p_ = pr[te]; yy = y[te]
            b.append(np.mean([(p_[yy == c] == c).mean() for c in range(C)])); t.append((p_ == yy).mean())
        NUM['mllmwdstylebacc'] = 100 * np.mean(b); NUM['mllmwdstyletop'] = 100 * np.mean(t)
    S = _load('exp_shift/*.csv')
    if len(S):
        scen = ['standard', 'classes 50%', 'classes 25%', 'long tail (x20)']; ms = ['Vanilla', 'ZLaP', 'CGPR', 'TransCLIP', 'StatA', 'Ours (inductive)', 'Ours (no balancing)', 'Ours', 'Ours-KB+StatA']
        NAME.update({'Ours (no balancing)': 'ViaPainter w/o balancing'})
        lines = ['\\begin{tabular}{l' + 'cc' * len(scen) + '}', '\\toprule', ' & ' + ' & '.join('\\multicolumn{2}{c}{' + sc.replace('%', '\\%') + '}' for sc in scen) + '\\\\',
                 ''.join(f'\\cmidrule(lr){{{2+2*i}-{3+2*i}}}' for i in range(len(scen))), 'Method & ' + ' & '.join(['WA & MP'] * len(scen)) + '\\\\', '\\midrule']
        for m in ms:
            cells = []
            for sc in scen:
                for d in DS:
                    x = S[(S.scenario == sc) & (S.method == m) & (S.dataset == d)].bacc
                    cells.append(f'{100*x.mean():.1f}' if len(x) else '--'); NUM[f'shift{sc}{m}{d}'] = 100 * x.mean() if len(x) else float('nan')
            lines.append(f'{NAME.get(m, m)} & ' + ' & '.join(cells) + '\\\\')
        lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_shift.tex', 'w').write('\n'.join(lines))
    Bt = _load('exp_beta/*.csv')
    if len(Bt):
        lines = ['\\begin{tabular}{lcccc}', '\\toprule', '$\\beta$ & WikiArt (ind) & MP100k (ind) & WikiArt (full) & MP100k (full)\\\\', '\\midrule']
        for be in sorted(Bt.beta.unique()):
            cells = []
            for mode in ('ind', 'full'):
                for d in DS:
                    x = Bt[(Bt.beta == be) & (Bt['mode'] == mode) & (Bt.dataset == d)].bacc; cells.append(f'{100*x.mean():.1f}'); NUM[f'beta{be}{mode}{d}'] = 100 * x.mean()
            lines.append(f'{be:g}' + (' (default)' if be == 0.5 else '') + ' & ' + ' & '.join(cells[0::2][:1] + cells[1::2][:1] + cells[0::2][1:] + cells[1::2][1:]) + '\\\\')
        lines += ['\\bottomrule', '\\end{tabular}']; open(f'{OUT}/tab_beta.tex', 'w').write('\n'.join(lines))

if __name__ == '__main__':
    revision_tables(); llm_cost_table(); caption_audit(); em_ablation(); confirm_tables(); nolabel_stats(); round3_numbers(); wdstyle_stats_table()
    primary_tables(); overlap_numbers(); combined_eval_table(); mllm_direct_table()
    review_numbers(); strata_boot_strict(); recognition_table()
    M = load('exp_main/*.csv'); Mb = M[M.backbone.isin(BB)]   # development partitions
    main_table(Mb, 'bacc', 'tab_dev_bacc.tex', 'bAcc'); main_table(Mb, 'top1', 'tab_dev_top1.tex', 'Top-1'); main_table_with_top1(Mb)
    paired_table(Mb, APP_REFS, 'tab_dev_paired.tex')
    secondary()
    write_numbers(); print(len(NUM), 'numbers')
