"""M6: are KB entries real painters? Random sample of 200 KB names per dataset (seed 0) looked up on English Wikipedia
(search API, top 3 hits). An entry counts as verified if a hit's title shares the entry's surname and the page summary
describes a painter/artist. Unverified != hallucinated (minor painters often lack an English article); the non-person
entries (studios, parenthetical qualifiers) are counted separately. -> results/an_hallucination.csv"""
import sys, re, json, time, urllib.parse, urllib.request
sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import textbank, names
UA = {'User-Agent': 'style-kb-audit/1.0 (research; contact CONTACT)'}
def get(url):
    for k in range(4):
        try: return json.loads(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20).read())
        except Exception: time.sleep(2 + 3 * k)
    return {}
ART = re.compile(r'\b(painter|artist|sculptor|printmaker|illustrator|draughtsman|draftsman|engraver|muralist|miniaturist|iconographer)\b', re.I)
rows = []
for ds in ('wikiart', 'mp100k'):
    pn = [str(n) for n in textbank.load(ds, 'ViT-B-32_openai')['pnames']]
    for n in np.random.default_rng(0).choice(pn, 200, replace=False):
        nonperson = bool(re.search(r'\(|\bstudio\b|\bworkshop\b|\bcircle of\b|\bschool of\b|\batelier\b', n.lower()))
        q = re.sub(r'\(.*?\)', '', n).strip(); sur = names.norm(q).split()[-1] if names.norm(q) else ''
        res = get('https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=3&srsearch=' + urllib.parse.quote(q))
        ok, title = False, ''
        for h in res.get('query', {}).get('search', []):
            if sur and sur in names.norm(h['title']).split():
                ex = get('https://en.wikipedia.org/w/api.php?action=query&prop=extracts&exintro=1&explaintext=1&format=json&titles=' + urllib.parse.quote(h['title']))
                txt = ' '.join(p.get('extract', '') for p in ex.get('query', {}).get('pages', {}).values())
                if ART.search(txt[:600]): ok, title = True, h['title']; break
            time.sleep(0.1)
        rows.append(dict(dataset=ds, name=n, nonperson=nonperson, verified=ok, wiki_title=title)); time.sleep(0.15)
    r = pd.DataFrame([x for x in rows if x['dataset'] == ds])
    print(ds, 'verified %.1f%%' % (100 * r.verified.mean()), 'non-person/qualified entries %.1f%%' % (100 * r.nonperson.mean()), flush=True)
pd.DataFrame(rows).to_csv('results/an_hallucination.csv', index=False)
