"""WD-Style: an independent painting-style benchmark (Reviewer 2, Major 2).
Labels: the painting-level 'movement' (P135) statements of Wikidata, restricted to the 11 movements with >=100 paintings
and >=25 creators that carry an image (P18) and a creator (P170); paintings with more than one of these movements are
dropped. Images: Wikimedia Commons (512 px thumbnails). Neither labels nor images come from WikiArt.
Output: data_wdstyle/meta.csv (qid, movement, creator qid/label, file, path), data_wdstyle/images/."""
import os, sys, json, time, urllib.parse, urllib.request, concurrent.futures as cf
import pandas as pd
UA = {'User-Agent': 'wd-style-benchmark/1.0 (academic research; CONTACT)'}
MOV = {'Q1474884': 'High Renaissance', 'Q40415': 'Impressionism', 'Q2352880': 'Dutch Golden Age', 'Q37068': 'Romanticism',
       'Q131808': 'Mannerism', 'Q37853': 'Baroque', 'Q34636': 'Art Nouveau', 'Q122960': 'Rococo', 'Q14378': 'Neoclassicism',
       'Q10857409': 'Realism', 'Q166713': 'Post-Impressionism'}
Q = """SELECT ?p ?m ?cr ?crLabel ?img WHERE { VALUES ?m { %s }
  ?p wdt:P31 wd:Q3305213; wdt:P135 ?m; wdt:P18 ?img; wdt:P170 ?cr.
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""" % ' '.join('wd:' + q for q in MOV)
os.makedirs('data_wdstyle/images', exist_ok=True)
url = 'https://query.wikidata.org/sparql?' + urllib.parse.urlencode(dict(query=Q, format='json'))
d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read())
rows = [dict(qid=b['p']['value'].split('/')[-1], mov=b['m']['value'].split('/')[-1], creator=b['cr']['value'].split('/')[-1],
             creator_label=b['crLabel']['value'], file=urllib.parse.unquote(b['img']['value'].split('/')[-1])) for b in d['results']['bindings']]
df = pd.DataFrame(rows)
nm = df.groupby('qid').mov.nunique(); df = df[df.qid.isin(nm[nm == 1].index)]
df = df.drop_duplicates('qid')  # one image / creator per painting (first binding)
df['style'] = df.mov.map(MOV); df['path'] = 'data_wdstyle/images/' + df.qid + '.jpg'
print(df['style'].value_counts().to_dict(), 'paintings', len(df), 'creators', df.creator.nunique(), flush=True)
def dl(r):
    if os.path.exists(r.path) and os.path.getsize(r.path) > 1000: return True
    u = 'https://commons.wikimedia.org/wiki/Special:FilePath/' + urllib.parse.quote(r.file) + '?width=512'
    for k in range(5):
        try:
            data = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
            if len(data) > 1000: open(r.path, 'wb').write(data); return True
        except Exception: time.sleep(3 + 5 * k)
    return False
with cf.ThreadPoolExecutor(4) as ex: ok = list(ex.map(dl, [r for _, r in df.iterrows()]))
df['ok'] = ok; df = df[df.ok]
from PIL import Image
good = []
for p in df.path:
    try: Image.open(p).convert('RGB'); good.append(True)
    except Exception: good.append(False)
df = df[good]; df.to_csv('data_wdstyle/meta.csv', index=False)
print('downloaded', len(df), df['style'].value_counts().to_dict(), 'creators', df.creator.nunique())
