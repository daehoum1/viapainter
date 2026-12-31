"""Round-3 review (R2, optional): automated consistency audit of the WD-Style labels (no human annotation).
For every WD-Style painting we fetch from Wikidata (i) its inception date (P571) and (ii) the movements (P135) of its creator,
and report: the share of paintings whose label is among the creator's movements (for creators with any movement statement),
and the share of dated paintings whose year lies within the movement's period (+-25 years; periods fixed a priori below).
-> results/an_wdstyle_audit.json"""
import json, time, urllib.parse, urllib.request, os
import pandas as pd
UA = {'User-Agent': 'wdstyle-audit/1.0 (academic research)'}
PERIOD = {'High Renaissance': (1490, 1530), 'Mannerism': (1520, 1600), 'Baroque': (1590, 1750), 'Dutch Golden Age': (1588, 1702),
          'Rococo': (1720, 1790), 'Neoclassicism': (1750, 1850), 'Romanticism': (1790, 1870), 'Realism': (1840, 1900),
          'Impressionism': (1860, 1910), 'Post-Impressionism': (1880, 1915), 'Art Nouveau': (1880, 1920)}
d = pd.read_csv('data_wdstyle/meta.csv'); CACHE = 'assets/wdstyle/audit_cache.json'
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
def fetch(ids):
    url = 'https://www.wikidata.org/w/api.php?' + urllib.parse.urlencode(dict(action='wbgetentities', ids='|'.join(ids), props='claims', format='json'))
    for k in range(5):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()).get('entities', {})
        except Exception: time.sleep(2 + 3 * k)
    return {}
ids = sorted((set(d.qid) | set(d.creator)) - set(cache))
for i in range(0, len(ids), 50):
    for q, e in fetch(ids[i:i + 50]).items():
        cl = e.get('claims', {})
        yr = [c['mainsnak']['datavalue']['value']['time'][1:5] for c in cl.get('P571', []) if c.get('mainsnak', {}).get('datavalue')]
        mv = [c['mainsnak']['datavalue']['value']['id'] for c in cl.get('P135', []) if c.get('mainsnak', {}).get('datavalue')]
        cache[q] = dict(year=int(yr[0]) if yr and yr[0].isdigit() else None, mov=mv)
    json.dump(cache, open(CACHE, 'w'))
cre_has = d.creator.map(lambda c: len(cache.get(c, {}).get('mov', [])) > 0)
cre_agree = [m in cache.get(c, {}).get('mov', []) for m, c in zip(d.mov, d.creator)]
yrs = d.qid.map(lambda q: cache.get(q, {}).get('year'))
inper = [(y is not None) and (PERIOD[s][0] - 25 <= y <= PERIOD[s][1] + 25) for y, s in zip(yrs, d['style'])]
out = dict(paintings=len(d), creators_with_movement=int(cre_has.sum()),
           creator_agree=float(pd.Series(cre_agree)[cre_has.values].mean()), dated=int(yrs.notna().sum()),
           within_period=float(pd.Series(inper)[yrs.notna().values].mean()),
           per_class_within_period={s: float(pd.Series(inper)[(d['style'] == s).values & yrs.notna().values].mean()) for s in PERIOD})
json.dump(out, open('results/an_wdstyle_audit.json', 'w'), indent=1); print(json.dumps(out, indent=1))
