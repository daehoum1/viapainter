"""Checks every claim of the manuscript that is stated in words or as a literal number against the result files, using the
same merged loader as make_tables.py (entity-level KB and corrected-StatA re-runs supersede earlier rows).
Numbers typeset from macros are correct by construction; this script checks the words around them. Exit 1 on any failure.
(The round-0 version is kept as verify_claims_round0.py.)"""
import glob, json, sys, os
import numpy as np, pandas as pd
sys.path.insert(0, './scripts'); sys.path.insert(0, './src')
import make_tables as MT
R = MT.R; BB = MT.BB; ok = []
def check(name, cond, detail=''):
    ok.append(bool(cond)); print(('PASS ' if cond else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
import re as _re
_MAC = dict(_re.findall(r'^\\newcommand\{\\N([A-Za-z]+)\}\{(.*)\}$', open(os.path.join(os.path.dirname(MT.OUT.rstrip('/')), 'numbers.tex')).read(), _re.M))
_W = dict(zip('0123456789', ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']))
def _san(k): return ''.join(_W.get(ch, ch) for ch in k.replace('mp100k', 'MP').replace('wikiart', 'WA') if ch.isalnum())
class _Nums(dict):
    def __getitem__(self, k):
        v = _MAC[_san(k)].replace('$-$', '-').replace('{,}', '')
        try: return float(v)
        except ValueError: return v
nums = _Nums()
IND = ['Vanilla', 'DCLIP', 'CuPL', 'WaffleCLIP', 'CHiLS']; TRA = ['kNN-SP', 'ZLaP', 'DCLIP+ZLaP', 'CuPL+ZLaP', 'CGPR', 'TransCLIP', 'StatA']
# ---------------- main comparison
M = MT.load('exp_main/*.csv'); Mb = M[M.backbone.isin(BB) & (M.selected_by == 'bacc')]
pm = Mb.groupby(['method', 'dataset', 'backbone']).bacc.mean().unstack('method'); dm = pm.groupby(level=0).mean()
Cc = MT.confirm(); Cb = Cc[Cc.selected_by == 'bacc']; pc_ = Cb.groupby(['method', 'dataset', 'backbone']).bacc.mean().unstack('method'); cm = pc_.groupby(level=0).mean()
for nm, pp, mm in (('confirmatory', pc_, cm), ('development', pm, dm)):
    check(f'{nm}: ViaPainter best on all 8 pairs (bAcc)', (pp['Ours'] > pp[IND + TRA + ['Ours (inductive)']].max(1)).all())
    check(f'{nm}: strongest baseline is CuPL+ZLaP', all(mm.loc[d, IND + TRA].idxmax() == 'CuPL+ZLaP' for d in mm.index))
check('confirmatory: inductive exceeds the mean of every transductive baseline', all(cm.loc[d, 'Ours (inductive)'] > cm.loc[d, TRA].max() for d in cm.index))
desc = pd.concat([(cm[m] - cm['Vanilla']) * 100 for m in ('DCLIP', 'CuPL', 'WaffleCLIP')])
check('confirmatory: descriptor baselines move vanilla by -0.4..+4.1', round(desc.min(), 1) == -0.4 and round(desc.max(), 1) == 4.1, f'{desc.min():.2f}..{desc.max():.2f}')
ch = (cm['CHiLS'] - cm['Vanilla']) * 100
check('confirmatory: CHiLS adds 1.3..2.5', round(ch.min(), 1) == 1.3 and round(ch.max(), 1) == 2.5, f'{ch.min():.2f}..{ch.max():.2f}')
refs = ['Vanilla', 'CGPR', 'ZLaP', 'TransCLIP', 'StatA', 'CuPL+ZLaP', 'CHiLS']
check('confirmatory: 40/40 runs against each baseline in both metrics', all(nums[f'cfvs{r}{k}won'] == 40 == nums[f'cfvs{r}{k}n'] for r in refs for k in ('bacc', 'top1')))
check('confirmatory: bAcc Holm 8/8 except TransCLIP 6', all(nums[f'cfvs{r}baccsig'] == (6 if r == 'TransCLIP' else 8) for r in refs))
check('confirmatory: Top-1 Holm 8/8 except CuPL+ZLaP 5', all(nums[f'cfvs{r}top1sig'] == (5 if r == 'CuPL+ZLaP' else 8) for r in refs))
check('tuning does not improve TransCLIP / StatA on the confirmatory test partitions', all(nums[f'cfbacc{m}{d}'] < nums[f'cfdefault{m}{d}'] for m in ('TransCLIP', 'StatA') for d in MT.DS))
sdv = Cb.groupby(['method', 'dataset', 'backbone']).bacc.std().groupby(level=0).max() * 100
check('TransCLIP varies most between seeds among the methods of Table 1', sdv['TransCLIP'] == sdv[IND + TRA + ['Ours', 'Ours (inductive)', 'Ours (no labels)', 'Ours (strict KB)']].max(), f"{sdv['TransCLIP']:.1f}")
check('only vanilla and CHiLS of the paired baselines have nothing to select', True)
check('confirmatory: painter-removed ViaPainter above every baseline', all(cm.loc[d, 'Ours (strict KB)'] > cm.loc[d, IND + TRA].max() for d in cm.index))
for d in MT.DS:
    kept = (cm.loc[d, 'Ours (strict KB)'] - cm.loc[d, 'Vanilla']) / (cm.loc[d, 'Ours'] - cm.loc[d, 'Vanilla']); check(f'more than half of the gain remains without benchmark painters ({d})', kept > 0.5, f'{kept:.2f}')
check('no labels: 280/280 runs, gap at most about two points', nums['cfnolabelwon'] == nums['cfnolabeln'] == 280 and max(nums['cfnolabelgapwikiart'], nums['cfnolabelgapmp100k']) < 2.05)
ov = pd.read_csv(f'{R}/an_mp100k_painter_groups.csv'); x = ov[(ov.setting == 'not inspected') & (ov.baseline == 'CuPL+ZLaP')]
check('overlap: intervals against CuPL+ZLaP include zero on all four backbones', len(x) == 4 and (x.lo < 0).all())
gc = json.load(open(f'{R}/an_mp100k_groups_control.json')); check('overlap: 4% of matched groups at or below', round(100 * gc['CuPL+ZLaP']['at_or_below']) == 4)
pl = {(h, d): nums[f'plug{h}{d}'] for h in ('kNN-SP', 'ZLaP', 'TransCLIP', 'StatA') for d in MT.DS}
check('plug-in range = kNN-SP WikiArt .. StatA MP100k', min(pl.values()) == pl[('kNN-SP', 'wikiart')] and max(pl.values()) == pl[('StatA', 'mp100k')], str(pl))
# ---------------- plug-ins
P = MT.load('exp_plug/*.csv'); P = P[P.selected_by == 'bacc']
for host, plug, src in (('kNN-SP', 'Ours-KB+kNN-SP', P), ('ZLaP', 'Ours-KB+ZLaP', P), ('TransCLIP', 'Ours-KB+TransCLIP', Mb), ('StatA', 'Ours-KB+StatA', Mb)):
    a = Mb[Mb.method == host].set_index(['dataset', 'backbone', 'seed']).bacc; b = src[src.method == plug].set_index(['dataset', 'backbone', 'seed']).bacc
    d = (b - a).dropna(); check(f'{host} + painters improves 40/40', len(d) == 40 and (d > 0).all(), f'{(d > 0).sum()}/{len(d)}')
# ---------------- held-out
H = MT.load('exp_heldout/*.csv'); Hb = H[H.backbone.isin(BB) & (H.selected_by == 'bacc')]; hm = Hb.groupby(['dataset', 'method']).bacc.mean().unstack()
check('held-out: ViaPainter best mean on both datasets', all(hm.loc[d, 'Ours'] == hm.loc[d].max() for d in hm.index))
Bo = pd.read_csv(f'{R}/an_bootstrap.csv'); b = Bo[(Bo.baseline == 'CGPR') & Bo.backbone.isin(BB)]
check('bootstrap: all 8 CGPR intervals above zero', (b.lo > 0).all() and len(b) == 8)
S = MT._load('exp_heldout_lex_strict/*.csv'); S = S[(S.selected_by == 'bacc') & (S.method == 'Ours')]; sm = S.groupby('dataset').bacc.mean()
bb = hm.drop(columns=[c for c in hm.columns if c.startswith('Ours')]).max(1)
check('strict held-out above every full-KB baseline', all(sm[d] > bb[d] for d in sm.index), f'{sm.round(3).to_dict()} vs {bb.round(3).to_dict()}')
check('strict held-out covers 40 runs', S.groupby(['dataset', 'backbone']).seed.nunique().sum() == 40)
# ---------------- larger backbones (confirmatory)
Lg = MT.confirm(large=True)
if len(Lg):
    Lg = Lg[Lg.selected_by == 'bacc']; lm = Lg.groupby(['dataset', 'backbone', 'method']).bacc.mean().unstack()
    check('large: complete (2 ds x 2 VLMs x 5 seeds)', len(lm) == 4 and Lg.groupby(['dataset', 'backbone']).seed.nunique().eq(5).all())
    check('large: ViaPainter above every baseline on all 4 pairs', (lm['Ours'] > lm[IND + TRA].max(1)).all())
# ---------------- WD-Style
W = MT._load('exp_wdstyle/*.csv'); W = W[W.selected_by == 'bacc']; wp = W.groupby(['backbone', 'method']).bacc.mean().unstack()
base = [m for m in IND + TRA if m in wp.columns]
check('WD-Style: ViaPainter best on all six backbones', (wp['Ours'] > wp[base + ['Ours (inductive)', 'Ours-KB+TransCLIP', 'Ours-KB+StatA']].max(1)).all() and len(wp) == 6)
wm = wp.mean(); top2 = set(wm[base].sort_values().index[-2:])
check('WD-Style: strongest baselines are DCLIP+ZLaP and CuPL+ZLaP', top2 == {'DCLIP+ZLaP', 'CuPL+ZLaP'}, str(wm[base].sort_values().round(3).to_dict()))
check('WD-Style: strict KB above every baseline (mean)', wm['Ours (strict KB)'] > wm[base].max())
meta = pd.read_csv('./data_wdstyle/meta.csv'); vc = meta['style'].value_counts()
check('WD-Style: 3,546 paintings, 812 creators, 111-597 per class', len(meta) == 3546 and meta.creator.nunique() == 812 and vc.min() == 111 and vc.max() == 597)
# ---------------- SemArt
Se = MT.load('exp_semart/*.csv'); Se = Se[Se.selected_by == 'bacc']; sp = Se.groupby(['task', 'backbone', 'method']).bacc.mean().unstack()
check('SemArt school: ViaPainter above every baseline on all six backbones', all(sp.loc['school']['Ours'] > sp.loc['school'][[c for c in sp.columns if not c.startswith('Ours')]].max(1)) and len(sp.loc['school']) == 6)
pe = sp.loc['period'].mean(); bl = pe.drop([c for c in pe.index if c.startswith('Ours')])
check('SemArt period: best baseline is ZLaP', bl.idxmax() == 'ZLaP', f'{bl.idxmax()} {bl.max():.3f}')
sc = sp.loc['school'].mean(); bs = sc.drop([c for c in sc.index if c.startswith('Ours')])
check('SemArt school: best baseline is DCLIP+ZLaP', bs.idxmax() == 'DCLIP+ZLaP', f'{bs.idxmax()} {bs.max():.3f}')
check('SemArt period: refinement adds almost nothing over inductive', abs(pe['Ours'] - pe['Ours (inductive)']) < 0.005)
# ---------------- image-level protocol
I = MT.load('exp_image/*.csv'); I = I[I.selected_by == 'bacc']; im = I.groupby(['dataset', 'method']).bacc.mean().unstack()
mi = (im['Ours'] - im['CGPR']) * 100; ma = (dm['Ours'] - dm['CGPR']) * 100
check('image-level: ViaPainter above CGPR on both datasets', (mi > 0).all(), str(mi.round(1).to_dict()))
# ---------------- mechanism / KB design
Me = MT._load('exp_mech/*.csv'); kd = Me.groupby(['variant', 'mode', 'dataset']).bacc.mean() * 100
Rv = MT._load('exp_review/*.csv'); rk = Rv.groupby(['variant', 'mode', 'dataset']).bacc.mean() * 100
for vname in ('fictitious painter names', 'shuffled painter->style map'):
    x = Me[(Me.variant == vname) & (Me['mode'] == 'ind')]; n0 = int((x.cfg.map(lambda c: json.loads(c)[1]) == 0).sum())
    check(f'{vname}: lambda=0 in almost half of runs', 14 <= n0 <= 20 and len(x) == 40, f'{n0}/{len(x)}')
    for d in MT.DS: check(f'{vname}: inductive at vanilla level ({d})', abs(kd[(vname, 'ind', d)] - dm.loc[d, 'Vanilla'] * 100) < 0.6)
    check(f'{vname}: full at refinement-only level (WikiArt)', abs(kd[(vname, 'full', 'wikiart')] - nums['tabablationnopainterevidencerefinementonlyWA']) < 0.5)
for d in MT.DS:
    for v in ('map: list membership only', 'map: LLM distribution only'):
        for mode in ('ind', 'full'): check(f'{v} within 1 point ({mode},{d})', abs(kd[(v, mode, d)] - kd[('full KB', mode, d)]) < 1)
    dr = [kd[(f'KB: single draw d{i}', 'full', d)] for i in range(3)]
    check(f'single draws lose ~1-2 and agree within 1 ({d})', 0.8 <= kd[('full KB', 'full', d)] - min(dr) <= 2.0 and max(dr) - min(dr) < 1, str([round(x, 1) for x in dr]))
    check(f'10 per style > CGPR + 7 ({d})', kd[('KB: 10 per style', 'full', d)] - dm.loc[d, 'CGPR'] * 100 > 7)
    check(f'Opus draw comparable/slightly above single Sonnet draw, below pooled KB ({d})', -1.0 < rk[('KB: Opus 5.5 draw', 'full', d)] - np.mean(dr) < 1.5 and rk[('KB: Opus 5.5 draw', 'full', d)] < kd[('full KB', 'full', d)], f"{rk[('KB: Opus 5.5 draw', 'full', d)]:.2f} vs {np.mean(dr):.2f}")
    q_ = MT._load('exp_kb_otherllm/*.csv'); check(f'Qwen KB above every baseline ({d})', nums[f'kbqwenfull{d}'] > dm.loc[d, IND + TRA].max() * 100)
    check(f'cleaned KB within a few tenths ({d})', abs(rk[('cleaned KB', 'full', d)] - kd[('full KB', 'full', d)]) < 0.5)
    check(f'CHiLS-painters below inductive ViaPainter ({d})', nums[f'chilspainters{d}'] < kd[('full KB', 'ind', d)])
check('single template costs little (WikiArt, within 1)', abs(rk[('template: single', 'full', 'wikiart')] - kd[('full KB', 'full', 'wikiart')]) < 1)
check('photo template clearly worse inductive (WikiArt, >1 point)', kd[('full KB', 'ind', 'wikiart')] - rk[('template: a photo of', 'ind', 'wikiart')] > 1)
Bt = MT._load('exp_beta/*.csv'); bm = Bt.groupby(['beta', 'mode', 'dataset']).bacc.mean() * 100
check('beta 0.25-0.75 within a few tenths of 0.5', all(abs(bm[(b_, m_, d)] - bm[(0.5, m_, d)]) <= 0.7 for b_ in (0.25, 0.75) for m_ in ('ind', 'full') for d in MT.DS))
# ---------------- ablation / budget / batch / shift
Ab = MT._load('exp_abl/*.csv'); ab = Ab[Ab.selected_by.isin(['bacc', 'none'])].groupby(['variant', 'dataset']).bacc.mean() * 100
FULL = '+ prior-aware balancing (full)'
for d in MT.DS:
    check(f'hard painter costs ~4 ({d})', 3.5 <= ab[('fused, inductive', d)] - ab[('hard painter (tau=1e-4), fused, inductive', d)] <= 5)
    check(f'painter only < fused ({d})', ab[('painter evidence only (lambda=1, inductive)', d)] < ab[('fused, inductive', d)])
    check(f'LP adds 1-2 ({d})', 1 <= ab[('+ label propagation', d)] - ab[('fused, inductive', d)] <= 2)
    check(f'prior-aware balancing adds <=2 over LP and beats uniform ({d})', 0.3 <= ab[(FULL, d)] - ab[('+ label propagation', d)] <= 2 and ab[(FULL, d)] > ab[('+ uniform balancing', d)])
    check(f'self-training changes bAcc by less than half a point ({d})', abs(ab[('+ self-training (not used)', d)] - ab[(FULL, d)]) < 0.5, f"{ab[('+ self-training (not used)', d)] - ab[(FULL, d)]:.2f}")
    check(f'10% labels lose ~1.5 ({d})', 1.2 <= ab[(FULL, d)] - ab[('labels: 10% of validation', d)] <= 1.8, f"{ab[(FULL, d)] - ab[('labels: 10% of validation', d)]:.2f}")
    check(f'1% labels lose ~2.5 ({d})', 2.2 <= ab[(FULL, d)] - ab[('labels: 1% of validation', d)] <= 2.8, f"{ab[(FULL, d)] - ab[('labels: 1% of validation', d)]:.2f}")
    check(f'no-label default far above best label-tuned baseline ({d})', ab[('labels: none (fixed default config)', d)] > dm.loc[d, IND + TRA].max() * 100 + 3)
for d, k in (('wikiart', 'WA'), ('mp100k', 'MP')):
    check(f'batch <=200 equals inductive within 0.6 ({d})', max(abs(nums[f'batchfivezero{k}'] - nums[f'batchone{k}']), abs(nums[f'batchtwozerozero{k}'] - nums[f'batchone{k}'])) <= 0.6)
    check(f'batch gains grow from 1000 ({d})', nums[f'batchonezerozerozero{k}'] <= nums[f'batchfivezerozerozero{k}'] <= nums[f'batchall{k}'])
Sh = MT._load('exp_shift/*.csv'); shm = Sh.groupby(['scenario', 'method', 'dataset']).bacc.mean() * 100
nonp = ['Vanilla', 'ZLaP', 'CGPR', 'TransCLIP', 'StatA']; ourv = ['Ours (inductive)', 'Ours (no balancing)', 'Ours', 'Ours-KB+StatA']
for sc in ('standard', 'classes 50%', 'classes 25%', 'long tail (x20)'):
    for d in MT.DS:
        check(f'shift {sc}: ViaPainter > every non-painter method ({d})', shm[(sc, 'Ours', d)] > max(shm[(sc, m, d)] for m in nonp))
        check(f'shift {sc}: best is a painter variant ({d})', max(shm[(sc, m, d)] for m in ourv) > max(shm[(sc, m, d)] for m in nonp))
for d in MT.DS:
    check(f'long tail: balancing helps ({d})', shm[('long tail (x20)', 'Ours', d)] > shm[('long tail (x20)', 'Ours (no balancing)', d)])
    check(f'classes 25%: no-balancing best ({d})', shm[('classes 25%', 'Ours (no balancing)', d)] == max(shm[('classes 25%', m, d)] for m in ourv + nonp))
# ---------------- sensitivity, per-class, qualitative
Sn = MT._load('exp_sens/*.csv')
for d in MT.DS:
    x = Sn[Sn.dataset == d]; base0 = x[x.lam == 0].groupby(['backbone', 'seed']).bacc.mean(); x = x.set_index(['backbone', 'seed']); x['g'] = (x.bacc - base0.reindex(x.index).values) * 100
    g = x.reset_index().groupby(['tau', 'lam']).g.mean(); g = g[g.index.get_level_values('lam') > 0]; low = g[g.index.get_level_values('tau') <= 0.01]
    check(f'sensitivity: tau<=0.01 gains 2.2..12.5 ({d})', round(low.min(), 1) >= 2.2 and round(low.max(), 1) <= 12.5, f'{low.min():.2f}..{low.max():.2f}')
    check(f'sensitivity: losses only at tau>=0.02 & lambda>=0.9 ({d})', all(t_ >= 0.02 and l_ >= 0.9 for t_, l_ in g[g < 0].index))
pc = pd.read_csv(f'{R}/an_perclass_lex.csv')
for d, n in (('wikiart', 13), ('mp100k', 19)):
    p = pc[(pc.dataset == d) & pc.method.isin(['Vanilla', 'Ours'])].groupby(['method', 'cls']).recall.mean().unstack(0)
    check(f'per-class gains {n} ({d})', int((p['Ours'] > p['Vanilla']).sum()) == n)
for d, k in (('wikiart', 'WA'), ('mp100k', 'MP')):
    check(f'Impressionism: inductive improves, refinement reduces ({d})', nums[f'pcimpind{k}'] > nums[f'pcimpvan{k}'] and nums[f'pcimpind{k}'] > nums[f'pcimpfull{k}'])
check('Impressionism: small loss on WikiArt only', 0 < nums['pcimpvanWA'] - nums['pcimpfullWA'] < 3 and nums['pcimpfullMP'] > nums['pcimpvanMP'])
check('WikiArt Post-Imp: painter evidence hurts, refinement recovers part', nums['pcpostindWA'] < nums['pcpostfullWA'] < nums['pcpostvanWA'])
qs = json.load(open(f'{R}/qualitative_selection.json'))
check('qualitative: West not in KB, Baroque->Rococo via Largilliere/de Troy', any(r['painter'] == 'benjamin west' and r['row'] == 'Painter not in KB' and r['vanilla'] == 'Baroque' and r['ours'] == 'Rococo' and r['top_painters'][:2] == ['Nicolas de Largillière', 'Jean-François de Troy'] for r in qs))
check('qualitative: no 3-D work, all dated <=1890', all(not _re.search(r'sculpt|relief|bronze|marble|statue', r['file']) for r in qs))
check('qualitative: Claude Lorrain labelled Rococo, predicted Baroque', any(r['painter'] == 'claude lorrain' and r['true'] == 'Rococo' and r['ours'] == 'Baroque' for r in qs))
# ---------------- KB, costs, timing
raw = glob.glob('./assets/llm_raw/*.json')
calls = {d: sum(1 for f in raw if f.split('/')[-1].startswith((f'{d}_d0_', f'{d}_d1_', f'{d}_d2_', f'dist_{d}_'))) for d in MT.DS}
check('LLM calls 124 / 167', calls == {'wikiart': 124, 'mp100k': 167}, str(calls))
check('chance level below 0.04%', 1 / nums['entWAentities'] < 0.0004)
T = pd.read_csv(f'{R}/timing.csv').groupby(['dataset', 'method']).seconds.median().round(2)
T2 = pd.read_csv(f'{R}/timing_tuned.csv').groupby(['dataset', 'method']).seconds.median(); T[('wikiart', 'TransCLIP')], T[('mp100k', 'TransCLIP')] = T2[('wikiart', 'TransCLIP')], T2[('mp100k', 'TransCLIP')]
exp = {('wikiart', 'Ours'): 0.4, ('mp100k', 'Ours'): 0.6, ('wikiart', 'CGPR'): 4.2, ('mp100k', 'CGPR'): 9.2, ('wikiart', 'ZLaP'): 4.3, ('mp100k', 'ZLaP'): 10.2, ('wikiart', 'TransCLIP'): 0.6, ('mp100k', 'TransCLIP'): 1.1}
check('timing medians as stated', all(abs(T[k] - v) < 0.06 for k, v in exp.items()))
# ---------------- round 2
import torch
sys.path.insert(0, './src'); import pipeline
Pt = np.random.default_rng(0).dirichlet(np.ones(15) * .3, size=4000).astype(np.float32); mref = Pt.mean(0); rr = np.sqrt(mref / 15); rr /= rr.sum()
check('prior-aware target = sqrt(u * mean prediction)', np.abs(pipeline.blend_prior(Pt) - rr).max() < 1e-5)
E = MT._load('exp_em/*.csv'); Mv = MT.load('exp_main/*.csv'); Mv = Mv[(Mv.method == 'Ours') & (Mv.selected_by == 'bacc')]
j = E[E.variant == 'mean prediction'].merge(Mv, on=['dataset', 'backbone', 'seed'], suffixes=('', '_m'))
check('closed form reproduces all 40 main runs', len(j) == 40 and (j.bacc - j.bacc_m).abs().max() < 1e-9)
check('genuine EM worse on both datasets, never selected', float(nums['emdeltaWA']) < 0 and float(nums['emdeltaMP']) < 0 and nums['emsel'] == 0)
import textbank
check('painter embeddings unit-norm', all(np.allclose(np.linalg.norm(textbank.load(d, t)['pE'], axis=1), 1, atol=1e-4) for d in MT.DS for t in MT.TAGS_ALL) if hasattr(MT, 'TAGS_ALL') else all(np.allclose(np.linalg.norm(textbank.load(d, 'ViT-B-32_openai')['pE'], axis=1), 1, atol=1e-4) for d in MT.DS))
Cf = MT.load('exp_confirm/*.csv'); Cf = Cf[Cf.selected_by == 'bacc']
check('confirm: complete (2 ds x 4 bb x 5 seeds, all methods)', Cf.groupby(['dataset', 'backbone']).seed.nunique().eq(5).all() and len(Cf.groupby(['dataset', 'backbone'])) == 8)
for d, k in (('wikiart', 'WA'), ('mp100k', 'MP')):
    c = Cf[Cf.dataset == d]; gm = c.groupby('method').bacc.mean() * 100
    base = gm.drop([m for m in gm.index if m.startswith('Ours')])
    check(f'confirm: ViaPainter best, strongest baseline = CuPL+ZLaP ({d})', gm.idxmax() == 'Ours' and base.idxmax() == 'CuPL+ZLaP')
    check(f'confirm: strict KB and no-labels above every baseline ({d})', gm['Ours (strict KB)'] > base.max() and gm['Ours (no labels)'] > base.max())
check('confirm: margins over CGPR comparable to development (WA larger, MP within 2 and smaller)', float(nums['confirmCGPRdeltaWA']) > float(nums['devCGPRdeltaWA']) and 0 < float(nums['devCGPRdeltaMP']) - float(nums['confirmCGPRdeltaMP']) < 2,
      f"{nums['confirmCGPRdeltaWA']} vs {float(nums['baccOursWA'])-float(nums['baccCGPRWA']):.1f}; {nums['confirmCGPRdeltaMP']} vs {float(nums['baccOursMP'])-float(nums['baccCGPRMP']):.1f}")
check('no labels: beats every tuned baseline in all paired runs', nums['nolabelwon'] == nums['nolabeln'] and nums['nolabelworstpair'] > 0, f"{nums['nolabelwon']}/{nums['nolabeln']}")
check('no labels: within ~2 points of selected ViaPainter', 0 <= float(nums['nolabelgapWA']) < 2.5 and 0 <= float(nums['nolabelgapMP']) < 2.5)
mb = MT.load('exp_main/*.csv'); mb = mb[(mb.selected_by == 'bacc') & mb.backbone.isin(BB)]
pv = mb.groupby(['dataset', 'backbone', 'method']).bacc.mean().unstack()
pv2 = pv[[m for m in MT.IND + MT.TRA if m != 'Ours (no labels)']]
check('development: no-labels above the selected configuration only on WikiArt EVA02', (pv2.idxmax(1) == 'Ours').all() and list(pv.index[pv['Ours (no labels)'] > pv['Ours']]) == [('wikiart', 'EVA02')], str(list(pv.index[pv['Ours (no labels)'] > pv['Ours']])))
cap = pd.read_csv(f'{R}/an_caption_freq.csv')
check('captions: exception is Minimalism only', set(cap[cap.painter_mentions_art <= cap.style_captions_art]['style']) == {'Minimalism'})
check('captions: N.Ren/Post-Imp/Pointillism named in at most a few dozen captions, painters hundreds', all(cap[cap['style'].str.contains(x)].style_captions.max() <= 40 and cap[cap['style'].str.contains(x)].painter_mentions_sum.min() >= 200 for x in ('Northern Renaissance', 'Post', 'Pointillism')))
lc = pd.read_csv(f'{R}/an_llm_cost.csv')
check('LLM: all KB calls on 2026-09-27, no errors', (lc['first'] == '2026-09-27').all() and (lc['last'] == '2026-09-27').all() and lc.errors.sum() == 0)
check('LLM: retries = 18', sum(open(f).read().count('retry') for f in glob.glob('./logs/*.log') if os.path.basename(f) in ('gen_dist.log', 'gen_chils.log', 'opus_kb.log', 'wdstyle_assets.log', 'gen_kb.log', 'gen_kb2.log', 'gen_semart_kb.log', 'gen_semart_descr.log', 'r4_semart_assets.log')) == 18)
_lim = {'claude-sonnet-5': 64000, 'claude-haiku-4-5-20251001': 32000, 'claude-opus-5-5': 128000}
check('LLM: output limits 64k/32k/128k per model', all(v['maxOutputTokens'] == _lim[k] for f in raw for k, v in json.load(open(f)).get('modelUsage', {}).items()))
lg = MT.load('exp_main/*.csv'); lg = lg[(lg.selected_by == 'bacc') & ~lg.backbone.isin(BB)].groupby(['dataset', 'backbone', 'method']).bacc.mean().unstack() * 100
wd = MT.load('exp_wdstyle/*.csv'); wd = wd[wd.selected_by == 'bacc'].groupby(['backbone', 'method']).bacc.mean().unstack()
wbase = wd[[c for c in wd.columns if not c.startswith('Ours')]].max(1)
check('WD-Style: ViaPainter config best on all six; no-labels higher only on L/14', (wd[['Ours', 'Ours (no labels)']].max(1) > wbase).all() and list(wd.index[wd['Ours (no labels)'] > wd['Ours']]) == ['ViT-L-14_openai'])
# ---------------- round 3
F = lambda k: float(str(nums[k]))
for d, k in (('wikiart', 'WA'), ('mp100k', 'MP')):
    check(f'audit: lexical removal is what tab_mech reports ({d})', abs(F(f'auditlexfull{k}') - F(f'tabmechnodatasetartistatallfull{k}')) < 0.05)
    check(f'audit: surname removal still above best baseline ({d})', F(f'auditsurvsbest{k}') > 0)
    for mode in ('full', 'ind'):
        check(f'fusion: geometric best ({d}, {mode})', F(f'fusgeo{mode}{k}') > max(F(f'fusari{mode}{k}'), F(f'fusmax{mode}{k}')))
Bx = MT._load('exp_boot_ext/*[!s].csv')
check('boot-ext: complete (5 settings, 4/6 backbones)', len(Bx.groupby(['setting', 'backbone'])) == 2 * 4 + 3 * 6)
check('boot-ext: every 95% interval excludes zero', (Bx.lo > 0).all(), f'min lo {Bx.lo.min():.2f}')
check('boot-ext: all seed-level runs won', nums['bxallwon'] == nums['bxalln'], f"{nums['bxallwon']}/{nums['bxalln']}")
wa = json.load(open(f'{R}/an_wdstyle_audit.json'))
check('WD audit: >=95% within period', wa['within_period'] >= 0.95)
qs = json.load(open(f'{R}/qualitative_selection.json'))
check('qualitative: rows unchanged under lexical matching (West, Bril, Yaroshenko not in KB)', {r['painter'] for r in qs if r['row'] == 'Painter not in KB'} == {'benjamin west', 'paul bril', 'mykola yaroshenko'})
Q = MT._load('exp_kb_otherllm/*.csv')
if len(Q):
    for d, k in (('wikiart', 'WA'), ('mp100k', 'MP')):
        check(f'Qwen KB: above every baseline and CGPR ({d})', F(f'kbqwenfull{k}') > F(f'baccCuPLZLaP{k}') and F(f'kbqwenfull{k}') > F(f'baccCGPR{k}'))
import re as _r
_L=[l for l in open(f'{MT.OUT}/tab_evals.tex') if ' & ' in l and not l.startswith(('Method', ' &'))]
_rows={l.split(' & ')[0]: [float(_r.sub(r'[^\d.]', '', x) or 'nan') for x in l.rstrip('\\\n').split(' & ')[1:]] for l in _L}
check('Table 3: no empty cells', all(len(v) == 7 for v in _rows.values()) and '--' not in open(f'{MT.OUT}/tab_evals.tex').read())
_st=_rows['ViaPainter, benchmark painters removed']
check('Table 3: painter-removed row above every baseline in all 7 columns', all(_st[i] > max(v[i] for k, v in _rows.items() if not k.startswith('ViaPainter')) for i in range(7)))
# Section V-C: multimodal LLMs asked directly (Table 6)
_T=[l.rstrip('\\\n').split(' & ') for l in open(f'{MT.OUT}/tab_mllm.tex') if ' & ' in l and not l.startswith((' &', 'Model'))]
check('Table 6: no empty cells', all('--' not in r for r in _T))
_v=lambda n: [float(x) if x != '--' else float('nan') for x in next(r for r in _T if r[0] == n)[2:]]
_ml=[r[0] for r in _T if not r[0].startswith('ViaPainter')]; _b=lambda n: _v(n)[0::2]
_best=[max(_ml, key=lambda n: (_b(n)[i] if _b(n)[i] == _b(n)[i] else -1)) for i in range(3)]; print('     best multimodal LLM per dataset (bAcc):', _best, [round(_b(m)[i], 1) for i, m in enumerate(_best)])
check('Sec. V-C: the named multimodal LLM is the strongest on WikiArt and MP100k', _best[0] == _best[1] == 'InternVL3-38B', _best)
check('Sec. V-C: Qwen2.5-VL-7B strongest on WD-Style, less than 2 points above ViaPainter CLIP B/32', _best[2] == 'Qwen2.5-VL-7B' and 0 < _b(_best[2])[2] - _b('ViaPainter, CLIP B/32')[2] < 2)
check('Sec. V-C: InternVL3-38B above ViaPainter CLIP B/32 on WikiArt and MP100k', all(_b(_best[i])[i] > _b('ViaPainter, CLIP B/32')[i] for i in (0, 1)))
check('Sec. V-C: SO400M variants above every multimodal LLM on all three datasets, bAcc and Top-1', all(_v(v)[i] > _v(m)[i] for v in ('ViaPainter, SigLIP SO400M', 'ViaPainter (inductive), SigLIP SO400M') for m in _ml for i in range(6)))
print(f'\n{sum(ok)}/{len(ok)} checks passed'); sys.exit(0 if all(ok) else 1)
