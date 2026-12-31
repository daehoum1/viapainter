"""Painter entity resolution against Wikidata (Reviewer 2, Major 1).
Every name (all KB variants, SemArt KBs, and every artist of the WikiArt / MP100k metadata) is searched with
wbsearchentities (labels + aliases, 10 candidates, after stripping parenthetical qualifiers). Candidates are kept if they are
humans (P31=Q5) whose occupation (P106) is an artist occupation; the one with the most sitelinks wins. Resolved names
carry the Wikidata QID, English label, birth year and art movements (P135). Unresolved names keep their own string key.
Cache: assets/wikidata/cache.json (resumable). Output: assets/wikidata/entities.json {name: {qid,label,movements,...}}"""
import sys, json, re, os, time, glob, urllib.parse, urllib.request, concurrent.futures as cf
import numpy as np, pandas as pd
sys.path.insert(0, 'src')
UA = {'User-Agent': 'painter-entity-resolution/1.0 (academic research; CONTACT)'}
API = 'https://www.wikidata.org/w/api.php?'
ART_OCC = {'Q1028181', 'Q483501', 'Q11569986', 'Q644687', 'Q15296811', 'Q1281618', 'Q1925963', 'Q3391743', 'Q10862983',
           'Q329439', 'Q13365770', 'Q18074503', 'Q7541856', 'Q1114448', 'Q42973', 'Q21550489', 'Q56845004', 'Q15472169'}
os.makedirs('assets/wikidata', exist_ok=True); CACHE = 'assets/wikidata/cache.json'
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {'search': {}, 'ent': {}}

def get(params):
    url = API + urllib.parse.urlencode(dict(params, format='json'))
    for k in range(6):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read())
        except Exception: time.sleep(2 + 4 * k)
    return {}

def clean(n):
    n = re.sub(r'\(.*?\)', '', str(n)); n = re.sub(r'\s+', ' ', n).strip(' ,;')
    return n

def search(name):
    q = clean(name)
    if q in cache['search']: return q, cache['search'][q]
    r = get(dict(action='wbsearchentities', search=q, language='en', type='item', limit=10))
    return q, [h['id'] for h in r.get('search', [])]

def fetch(ids):
    r = get(dict(action='wbgetentities', ids='|'.join(ids), props='claims|sitelinks|labels', languages='en'))
    out = {}
    for qid, e in r.get('entities', {}).items():
        cl = e.get('claims', {})
        vals = lambda p: [c['mainsnak'].get('datavalue', {}).get('value', {}).get('id') for c in cl.get(p, []) if c.get('mainsnak', {}).get('datavalue')]
        born = [c['mainsnak']['datavalue']['value'].get('time', '')[1:5] for c in cl.get('P569', []) if c.get('mainsnak', {}).get('datavalue')]
        out[qid] = dict(human='Q5' in vals('P31'), occ=vals('P106'), mov=vals('P135'), sl=len(e.get('sitelinks', {})),
                        label=e.get('labels', {}).get('en', {}).get('value', ''), born=born[0] if born else '')
    return out

if __name__ == '__main__':
    names = set()
    for f in glob.glob('cache/textbank/*_ViT-B-32_openai.npz'):
        names |= {str(n) for n in np.load(f, allow_pickle=True)['pnames']}
    for f in glob.glob('cache/kb_*_ViT-B-32_openai.npz'):
        names |= {str(n) for n in np.load(f, allow_pickle=True)['names']}
    if os.path.exists('assets/wdstyle/painter_kb.json'):
        wk = json.load(open('assets/wdstyle/painter_kb.json'))['kb']
        names |= {str(n) for dr in wk.values() for v in dr.values() for n in v}
    for f in glob.glob('assets/semart_kb_*.json'):
        sk = json.load(open(f))['kb']; names |= {str(n) for dr in sk.values() for v in dr.values() for n in v}
    ds_art = set(json.load(open('results/all_dataset_artists.json')))
    names |= ds_art
    print(len(names), 'names to resolve', flush=True)
    todo = [n for n in names if clean(n) not in cache['search']]
    with cf.ThreadPoolExecutor(12) as ex:
        for i, (q, ids) in enumerate(ex.map(search, todo)):
            cache['search'][q] = ids
            if i % 500 == 0: print('search', i, len(todo), flush=True); json.dump(cache, open(CACHE, 'w'))
    json.dump(cache, open(CACHE, 'w'))
    allids = sorted({i for ids in cache['search'].values() for i in ids} - set(cache['ent']))
    batches = [allids[i:i + 50] for i in range(0, len(allids), 50)]
    with cf.ThreadPoolExecutor(4) as ex:
        for k, r in enumerate(ex.map(fetch, batches)):
            cache['ent'].update(r)
            if k % 50 == 0: print('fetch', k, len(batches), flush=True); json.dump(cache, open(CACHE, 'w'))
    json.dump(cache, open(CACHE, 'w'))
    res = {}
    for n in names:
        cands = [(i, cache['ent'].get(i)) for i in cache['search'].get(clean(n), [])]
        ok = [(i, e) for i, e in cands if e and e['human'] and set(e['occ']) & ART_OCC]
        if ok:
            i, e = max(ok, key=lambda t: t[1]['sl'])
            res[n] = dict(qid=i, label=e['label'], movements=e['mov'], born=e['born'], sitelinks=e['sl'])
        else: res[n] = dict(qid=None)
    json.dump(res, open('assets/wikidata/entities.json', 'w'), indent=0, ensure_ascii=False)
    r = pd.Series({n: v['qid'] is not None for n, v in res.items()})
    print('resolved %.1f%% of %d names' % (100 * r.mean(), len(r)), '| dataset artists resolved %.1f%%' % (100 * r[list(ds_art)].mean()))
