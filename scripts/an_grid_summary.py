"""Revision 1, E1: authors' constants (results_submitted/) against validation-tuned TransCLIP / StatA (results/*_grid) on every evaluation,
next to ViaPainter (results/*_r5 when complete, else as submitted) and the best other baseline. -> results/an_grid_summary.csv
Mean bAcc (%) over seeds and backbones, configurations selected on bAcc."""
import importlib.util as iu, os, glob, pandas as pd
def mt(root):
    os.environ['VP_RESULTS'] = root; os.environ['VP_TABLES'] = '/tmp/claude-0/vp_unused'; sp = iu.spec_from_file_location('vp', 'scripts/make_tables.py'); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
OLD, NEW = mt(os.path.abspath('results_submitted')), mt(os.path.abspath('results')); BB, L = OLD.BB, OLD.BBL; R = []
def add(name, top, flt, bbs):
    pat = f'{top}/*.csv'; sel = lambda d: (lambda d: d[(d.selected_by == 'bacc') & d.backbone.isin(bbs)])(flt(d))
    o, n = sel(OLD.load(pat)), sel(NEW._load(f'{top}_grid/*.csv')); r5 = NEW._load(f'{top}_r5/*.csv'); r5 = sel(r5) if len(r5) else r5
    k = ['backbone', 'seed']; mine = lambda d: d[d.method == 'Ours'].set_index(k).bacc; ref = mine(r5) if len(r5) and len(mine(r5)) == len(mine(o)) else mine(o)
    m = lambda d, q: 100 * d[d.method == q].bacc.mean(); oth = [q for q in o.method.unique() if not q.startswith('Ours') and q not in ('TransCLIP', 'StatA')]; best = max(oth, key=lambda q: m(o, q))
    r = dict(setting=name, VP_submitted=m(o, 'Ours'), VP_new=100 * ref.mean() if ref is not mine(o) and len(r5) and len(mine(r5)) == len(mine(o)) else float('nan'), best_other=f'{best} {m(o, best):.1f}', CGPR=m(o, 'CGPR'))
    for h in ('TransCLIP', 'StatA'):
        d = (ref - n[n.method == h].set_index(k).bacc); assert d.notna().all() and len(d) == len(ref), name
        r.update({h: m(o, h), h + '*': m(n, h), h[0] + '*won': f'{int((d > 0).sum())}/{len(d)}', 'min' + h[0]: 100 * d.min(), h[0] + '+P': m(o, 'Ours-KB+' + h), h[0] + '+P*': m(n, 'Ours-KB+' + h)})
    R.append(r)
for ds in ('wikiart', 'mp100k'):
    f = lambda d, ds=ds: d[d.dataset == ds]
    for a, top, b in (('development', 'exp_main', BB), ('confirmatory', 'exp_confirm', BB), ('held-out', 'exp_heldout', BB), ('large', 'exp_main', L), ('image-level', 'exp_image', BB)): add(f'{a} {ds}', top, f, b)
add('WD-Style', 'exp_wdstyle', lambda d: d, BB + L)
for q in ('school', 'period'): add(f'SemArt {q}', 'exp_semart', lambda d, q=q: d[d.task == q], BB + L)
T = pd.DataFrame(R); T.to_csv('results/an_grid_summary.csv', index=False); pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40); print(T.round(1).to_string())
