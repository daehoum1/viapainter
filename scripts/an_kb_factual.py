"""Reviewer 2, Major 4: factual accuracy of the LLM painter KB against Wikidata.
For every KB entity resolved to Wikidata, its art movements (P135) are mapped to the dataset's classes with the fixed table
below (WikiArt merges follow the 27->15 map of the benchmark; ambiguous movements such as plain 'Renaissance' are not
mapped). Among entities with at least one mapped movement we report:
  agree  - the LLM's dominant style (argmax pi) is one of the Wikidata movements,
  mass   - the LLM map's total mass on the Wikidata movements,
  chance - the same agreement after randomly permuting the LLM rows (1,000 permutations).
Also: resolution rate, alias statistics, share of entries that are not persons. -> results/an_kb_factual.csv"""
import sys, json, re; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import textbank, entities, names as N
MOV = json.load(open('assets/wikidata/movements.json'))['labels']
COMMON = {'impressionism': 'Impressionism', 'american impressionism': 'Impressionism', 'baroque': 'Baroque', 'baroque painting': 'Baroque',
          'flemish baroque painting': 'Baroque', 'dutch golden age painting': 'Baroque', 'caravaggisti': 'Baroque', 'rococo': 'Rococo',
          'cubism': 'Cubism', 'analytic cubism': 'Cubism', 'synthetic cubism': 'Cubism', 'symbolism': 'Symbolism',
          'expressionism': 'Expressionism', 'german expressionism': 'Expressionism', 'die brucke': 'Expressionism', 'der blaue reiter': 'Expressionism',
          'abstract expressionism': 'Abstract Expressionism', 'action painting': 'Abstract Expressionism', 'realism': 'Realism', 'french realism': 'Realism',
          'art nouveau': 'Art Nouveau', 'vienna secession': 'Art Nouveau', 'jugendstil': 'Art Nouveau', 'modern style': 'Art Nouveau',
          'post impressionism': 'Post-Impressionism', 'pop art': 'Pop Art', 'minimalism': 'Minimalism', 'minimal art': 'Minimalism',
          'northern renaissance': 'Northern Renaissance', 'early netherlandish painting': 'Northern Renaissance', 'german renaissance': 'Northern Renaissance'}
WA = dict(COMMON, **{'fauvism': 'Expressionism', 'early renaissance': 'Italian Renaissance', 'high renaissance': 'Italian Renaissance',
                     'italian renaissance': 'Italian Renaissance', 'mannerism': 'Italian Renaissance', 'pointillism': 'Pointillism',
                     'neo impressionism': 'Pointillism', 'divisionism': 'Pointillism', 'new realism': 'Realism', 'contemporary realism': 'Realism'})
MP = dict(COMMON, **{'early renaissance': 'Early Renaissance', 'high renaissance': 'High Renaissance', 'mannerism': 'Mannerism (Late Renaissance)',
                     'romanticism': 'Romanticism', 'neoclassicism': 'Neoclassicism', 'surrealism': 'Surrealism', 'ukiyo e': 'Ukiyo-e',
                     'naive art': 'Naïve Art (Primitivism)', 'primitivism': 'Naïve Art (Primitivism)', 'art informel': 'Art Informel', 'tachisme': 'Art Informel'})
WD = dict(COMMON, **{'high renaissance': 'High Renaissance', 'mannerism': 'Mannerism', 'romanticism': 'Romanticism', 'neoclassicism': 'Neoclassicism',
                     'dutch golden age painting': 'Dutch Golden Age'})
NAMEFIX = {'Art Nouveau': {'wikiart': 'Art Nouveau Modern', 'mp100k': 'Art Nouveau (Modern)', 'wdstyle': 'Art Nouveau'},
           'Post-Impressionism': {'wikiart': 'Post Impressionism', 'mp100k': 'Post-Impressionism', 'wdstyle': 'Post-Impressionism'}}
norm = lambda s: re.sub(r'[^a-z ]', '', N.norm(s))
rows, summ = [], []
for ds, table in (('wikiart', WA), ('mp100k', MP), ('wdstyle', WD)):
    try: B = textbank.load(ds, 'ViT-B-32_openai')
    except FileNotFoundError: continue
    cls = list(textbank.WD_STYLES) if ds == 'wdstyle' else textbank.class_names(ds)
    M = B['pM'] / B['pM'].sum(1, keepdims=True); E = entities.ent(); keys = B['pkeys']; var = B['pvariants']
    tgt = []
    for k, v in zip(keys, var):
        movs = set()
        if not str(k).startswith('s:'):
            rec = next((E[n] for n in v.split('|') if E.get(n, {}).get('qid') == k), None)
            for q in (rec or {}).get('movements') or []:
                c = table.get(norm(MOV.get(q, '')))
                if c: c = NAMEFIX.get(c, {}).get(ds, c); movs.add(cls.index(c)) if c in cls else None
        tgt.append(movs)
    has = np.array([len(t) > 0 for t in tgt]); top = M.argmax(1)
    agree = np.array([top[i] in tgt[i] for i in range(len(tgt))]); mass = np.array([M[i, list(tgt[i])].sum() if tgt[i] else np.nan for i in range(len(tgt))])
    rng = np.random.default_rng(0); ch = []
    for _ in range(1000):
        p = rng.permutation(len(top)); ch.append(np.mean([top[p[i]] in tgt[i] for i in np.where(has)[0]]))
    resolved = np.array([not str(k).startswith('s:') for k in keys])
    nonperson = np.array([all(re.search(r'\(|\bstudio\b|\bworkshop\b|\bcircle of\b|\bschool of\b', x.lower()) for x in v.split('|')) for v in var])
    n_names = len(B['pnames_raw']) if 'pnames_raw' in B else len(keys)
    summ.append(dict(dataset=ds, names=n_names, entities=len(keys), alias_merged_names=int(sum(len(v.split('|')) for v in var if '|' in v)),
                     resolved=100 * resolved.mean(), nonperson=100 * nonperson.mean(), with_movement=int(has.sum()),
                     agree=100 * agree[has].mean(), mass=100 * np.nanmean(mass[has]), chance=100 * np.mean(ch)))
    print(summ[-1], flush=True)
pd.DataFrame(summ).to_csv('results/an_kb_factual.csv', index=False)
