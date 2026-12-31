"""All LLM assets for WD-Style from the 11 style names only, with exactly the prompts used for WikiArt / MP100k:
painter KB (3 list draws N=100/150/150 + distribution pass), CHiLS sub-categories, CGPR concept phrases (CGPR's own
prompt), DCLIP and CuPL descriptors (CAPR's faithful reproductions). -> assets/wdstyle/*.json"""
import sys, os, json, re, subprocess, shutil, time, concurrent.futures as cf
sys.path.insert(0, 'scripts'); sys.path.insert(0, './external/llm_baselines'); sys.path.insert(0, './datasets/contrastive_concepts/src')
from encode_kb import norm
import gen_artist_kb as G, gen_artist_dist as D, gen_chils_kb as H
STYLES = ['High Renaissance', 'Impressionism', 'Dutch Golden Age', 'Romanticism', 'Mannerism', 'Baroque', 'Art Nouveau',
          'Rococo', 'Neoclassicism', 'Realism', 'Post-Impressionism']
OUT = 'assets/wdstyle'; RAW = f'{OUT}/raw'; os.makedirs(RAW, exist_ok=True)
EMPTY = G.EMPTY
def claude(system, prompt, rawf, pat=None, model='claude-sonnet-5'):
    """pat=None: plain-text answer (returned as text); otherwise the regex-extracted JSON is parsed and returned."""
    if not os.path.exists(rawf):
        for k in range(5):
            try:
                out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', model, '--system-prompt', system, '--tools', '',
                                      '--no-session-persistence', '--output-format', 'json', prompt], cwd=EMPTY, capture_output=True, text=True, timeout=900)
                d = json.loads(out.stdout); assert not d.get('is_error') and d.get('result')
                if pat: json.loads(re.search(pat, d['result'], re.S).group(0))
                json.dump(d, open(rawf, 'w')); break
            except Exception as e: print('retry', rawf, repr(e)[:100], flush=True); time.sleep(20)
    t = json.load(open(rawf))['result']
    return json.loads(re.search(pat, t, re.S).group(0)) if pat else t
slug = lambda s: re.sub(r'[^A-Za-z0-9]+', '_', s)
jobs = [('list', s, dr, n) for dr, n in (('d0', 100), ('d1', 150), ('d2', 150)) for s in STYLES]
def run_list(j):
    _, s, dr, n = j
    return s, dr, claude(G.SYSTEM, G.PROMPT.format(n=n, style=s), f'{RAW}/list_{dr}_{slug(s)}.json', r'\[.*\]')
kb = {dr: {} for dr in ('d0', 'd1', 'd2')}
with cf.ThreadPoolExecutor(8) as ex:
    for s, dr, names in ex.map(run_list, jobs): kb[dr][s] = names
seen = {}
for dr in kb:
    for s in STYLES:
        for n in kb[dr][s]: seen.setdefault(norm(n), n)
painters = sorted(seen.values()); batches = [painters[i:i + 40] for i in range(0, len(painters), 40)]
def run_dist(a):
    i, b = a; return claude(D.SYSTEM, D.PROMPT.format(styles='; '.join(STYLES), names='\n'.join(b)), f'{RAW}/dist_{i:03d}.json', r'\{.*\}')
dist = {}
with cf.ThreadPoolExecutor(8) as ex:
    for r in ex.map(run_dist, enumerate(batches)): dist.update(r)
json.dump({'model': 'claude-sonnet-5', 'list_prompt': G.PROMPT, 'dist_prompt': D.PROMPT, 'classes': STYLES, 'kb': kb, 'dist': dist}, open(f'{OUT}/painter_kb.json', 'w'), indent=1, ensure_ascii=False)
print('painters', len(painters), flush=True)
chils = {s: claude(H.SYSTEM, H.PROMPT.format(n=40, style=s), f'{RAW}/chils_{slug(s)}.json', r'\[.*\]') for s in STYLES}
json.dump({'prompt': H.PROMPT, 'kb': chils}, open(f'{OUT}/chils.json', 'w'), indent=1, ensure_ascii=False)
sys.path.insert(0, './external/hyper/scripts'); import generate_style_concepts as CG
cg = {s: claude(CG.SYSTEM_PROMPT, CG.PROMPT_TEMPLATE.format(display_name=s), f'{RAW}/cgpr_{slug(s)}.json', r'\[.*\]') for s in STYLES}
json.dump(cg, open(f'{OUT}/cgpr_concepts_raw.json', 'w'), indent=1, ensure_ascii=False)
import rev_llm_baselines as R
names = {s: f'{s} painting' for s in STYLES}; dclip, cupl = {}, {s: [] for s in STYLES}
for s in STYLES:
    t = claude(R.SYSTEM, R.dclip_prompt(names[s]), f'{RAW}/dclip_{slug(s)}.json')
    dclip[s] = R.stringtolist('- ' + t if not t.lstrip().startswith('-') else t)
for s in STYLES:
    for qi, q in enumerate(R.cupl_questions(names[s])):
        t = claude(R.SYSTEM, R.CUPL_WRAP.format(q=q), f'{RAW}/cupl_{slug(s)}_{qi}.json')
        sents = [re.sub(r'^\s*[-\d.)]*\s*', '', l).strip() for l in t.split('\n')]
        cupl[s] += [x if x.endswith('.') else x + '.' for x in sents if len(x) > 3][:10]
meta = dict(model='claude-sonnet-5', system_prompt=R.SYSTEM, category_strings=names, cupl_wrapper=R.CUPL_WRAP)
json.dump({'_meta': meta, **dclip}, open(f'{OUT}/dclip.json', 'w'), indent=1, ensure_ascii=False)
json.dump({'_meta': meta, **cupl}, open(f'{OUT}/cupl.json', 'w'), indent=1, ensure_ascii=False)
print('done', {s: (len(dclip[s]), len(cupl[s]), len(chils[s]), len(cg[s])) for s in STYLES})
