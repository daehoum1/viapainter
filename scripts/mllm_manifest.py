"""Image paths, labels and option lists of every evaluation set for scripts/exp_mllm_vllm.py (which runs in a separate environment)."""
import sys, os, json; sys.path.insert(0, 'src'); sys.path.insert(0, './external/ugsp')
import pandas as pd, data, textbank
from lab import Pool, TAGS
from ugsp.clip_encoder import STYLE_DISPLAY_NAMES
os.makedirs('results/exp_mllm', exist_ok=True); M = {}
for ds in ('wikiart', 'mp100k'):
    P = Pool(ds, TAGS[0]); disp = [STYLE_DISPLAY_NAMES.get(c, c) if ds == 'wikiart' else c for c in P.class_names]
    M[f'{ds}_pool'] = dict(paths=[str(p) for p in P.paths()], labels=[int(i) for i in P.labels], disp=disp)
    _, _, y, _, fn = data.heldout(ds, TAGS[0]); M[f'{ds}_heldout'] = dict(paths=[f'{data.IMG_ROOT[ds]}/{f}' for f in fn], labels=[int(i) for i in y], disp=disp)
d = pd.read_csv('data_wdstyle/meta.csv'); cn = list(textbank.WD_STYLES)
M['wdstyle_pool'] = dict(paths=list(d.path), labels=[cn.index(s) for s in d['style']], disp=cn)
for k, v in M.items(): print(k, len(v['paths']), 'missing files:', sum(not os.path.exists(p) for p in v['paths'][::50]), v['disp'][:4])
json.dump(M, open('results/exp_mllm/manifest.json', 'w'))
