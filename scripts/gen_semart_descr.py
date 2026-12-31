"""DCLIP and CuPL descriptors for the SemArt tasks with CAPR's faithful reproductions (same prompts, same parser, Sonnet 5)."""
import sys, os, re, json
sys.path.insert(0, './external/llm_baselines'); sys.path.insert(0, './datasets/contrastive_concepts/src')
import rev_llm_baselines as R
from concurrent.futures import ThreadPoolExecutor
task = sys.argv[1]; classes = json.load(open('data_semart/classes.json'))[task]
names = {c: (f'{c} school painting' if task == 'school' else f'painting from {c.split("-")[0]} to {c.split("-")[1]}') for c in classes}
A = os.path.abspath('assets/llm_baselines'); os.makedirs(f'{A}/raw/semart_{task}', exist_ok=True); R.ASSETS = A
jobs = []
for c, cat in names.items():
    slug = re.sub(r'[^A-Za-z0-9]+', '_', c)
    jobs.append(('dclip', c, 0, R.dclip_prompt(cat), f'{A}/raw/semart_{task}/dclip_{slug}.json'))
    for qi, q in enumerate(R.cupl_questions(cat)):
        jobs.append(('cupl', c, qi, R.CUPL_WRAP.format(q=q), f'{A}/raw/semart_{task}/cupl_{slug}_{qi}.json'))
with ThreadPoolExecutor(8) as ex: res = list(ex.map(lambda j: (j[0], j[1], j[2], R.claude(R.SYSTEM, j[3], j[4])), jobs))
dclip, cupl = {}, {c: [] for c in names}
for kind, c, qi, text in res:
    if kind == 'dclip': dclip[c] = R.stringtolist('- ' + text if not text.lstrip().startswith('-') else text)
    else:
        sents = [re.sub(r'^\s*[-\d.)]*\s*', '', l).strip() for l in text.split('\n')]
        cupl[c] += [s if s.endswith('.') else s + '.' for s in sents if len(s) > 3][:10]
meta = dict(model=R.MODEL, system_prompt=R.SYSTEM, category_strings=names, cupl_wrapper=R.CUPL_WRAP)
json.dump({'_meta': meta, **dclip}, open(f'{A}/dclip_semart_{task}.json', 'w'), indent=1, ensure_ascii=False)
json.dump({'_meta': meta, **cupl}, open(f'{A}/cupl_semart_{task}.json', 'w'), indent=1, ensure_ascii=False)
print(task, [len(v) for v in dclip.values()], [len(v) for v in cupl.values()])
