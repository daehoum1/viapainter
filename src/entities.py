"""Entity-level painter handling (Reviewer 2, Major 1).
Every name resolves to an entity key: the Wikidata QID when resolution succeeded, otherwise its normalized string.
- canon(names, E, Mc, Md): merge aliases -> one row per entity. Embedding = normalized mean of the variants' prompt-ensembled
  embeddings; membership counts are summed; LLM distributions are averaged.
- kb_entity_hits(kb_keys, artists): KB rows whose ENTITY matches any dataset artist's entity (QID), or, for unresolved
  names, the previous string rule (exact normalized name or same first+last token). Removal is therefore at entity level,
  covering every alias.
"""
import json, numpy as np
import names as N
_ENT = None
def ent():
    global _ENT
    if _ENT is None: _ENT = json.load(open('./assets/wikidata/entities.json'))
    return _ENT
_LAB = None
def label_index():
    """normalized English label of every resolved entity -> QID (used only when a name itself did not resolve;
    labels shared by several entities are dropped as ambiguous)."""
    global _LAB
    if _LAB is None:
        idx = {}
        for v in ent().values():
            if v.get('qid'):
                k = N.norm(v.get('label', ''))
                if k: idx.setdefault(k, set()).add(v['qid'])
        _LAB = {k: next(iter(q)) for k, q in idx.items() if len(q) == 1}
    return _LAB
def key(name):
    e = ent().get(str(name)) or ent().get(str(name).strip())
    if e and e.get('qid'): return e['qid']
    k = N.norm(str(name).split('(')[0]); q = label_index().get(k)
    return q if q else 's:' + N.norm(name)
def canon(names, E, Mc, Md=None):
    keys = [key(n) for n in names]; order, groups = [], {}
    for i, k in enumerate(keys):
        if k not in groups: groups[k] = []; order.append(k)
        groups[k].append(i)
    Ee = np.stack([E[groups[k]].mean(0) for k in order]); Ee /= np.linalg.norm(Ee, axis=1, keepdims=True)
    Mce = np.stack([Mc[groups[k]].sum(0) for k in order])
    Mde = None if Md is None else np.stack([Md[groups[k]].mean(0) for k in order])
    label = [ent().get(names[groups[k][0]], {}).get('label') or names[groups[k][0]] for k in order]
    return dict(keys=np.array(order), groups=[groups[k] for k in order], E=Ee.astype(np.float32), Mc=Mce, Md=Mde, label=np.array(label),
                variants=np.array(['|'.join(names[i] for i in groups[k]) for k in order]))
def artist_keys(artists):
    return {key(a) for a in artists}
def kb_entity_hits(kb_keys, kb_variants, artists):
    ak = artist_keys(artists)
    strhit = N.kb_hits([v.split('|')[0] for v in kb_variants], artists)
    anyvar = np.array([any(N.kb_hits(v.split('|'), artists)) for v in kb_variants])
    return np.array([k in ak for k in kb_keys]) | strhit | anyvar
def image_entity_in_kb(kb_keys, kb_variants, artists):
    ks = set(kb_keys); allv = [x for v in kb_variants for x in v.split('|')]
    sh = N.image_in_kb(allv, artists)
    return np.array([key(a) in ks for a in artists]) | sh

# ---- Round-3 review (R1-1): lexical alias matching on top of QID + string rules. Opt-in via ENTITY_LEXICAL=1 so that runs
# started before this change are unaffected. A KB entity (any of its name variants) matches a dataset artist if, after ASCII
# folding and lower-casing: the token sets are equal ('nolde emil'); first initial + surname agree; one full name (>=2 tokens)
# is contained in the other ('clyfford still jr era followers'); or rapidfuzz token_sort_ratio >= 90 ('georges bracque').
# Liberal matching removes more KB entries and marks more images as 'painter in KB', i.e. it is conservative for every claim.
import os as _os, re as _re
def _n(s): return _re.sub(r'\s+', ' ', N.norm(str(s).split('(')[0])).strip()
def _lex_index(artists):
    A = sorted({_n(a) for a in artists if _n(a)})
    return dict(A=A, set=set(A), tok={frozenset(a.split()) for a in A if len(a.split()) > 1},
                init={(a.split()[0][0], a.split()[-1]) for a in A if len(a.split()) > 1}, multi=[a for a in A if len(a.split()) > 1])
def _lex_match(v, I):
    from rapidfuzz import fuzz, process
    t = v.split()
    if not t: return False
    if v in I['set']: return True
    if len(t) > 1 and (frozenset(t) in I['tok'] or (t[0][0], t[-1]) in I['init']): return True
    if len(t) > 1 and any((' ' + a + ' ') in (' ' + v + ' ') or (' ' + v + ' ') in (' ' + a + ' ') for a in I['multi']): return True
    return process.extractOne(v, I['A'], scorer=fuzz.token_sort_ratio, score_cutoff=90) is not None
def lexical_on(): return _os.environ.get('ENTITY_LEXICAL') == '1'
_kb_entity_hits0, _image_entity_in_kb0 = kb_entity_hits, image_entity_in_kb
def kb_entity_hits(kb_keys, kb_variants, artists):
    h = _kb_entity_hits0(kb_keys, kb_variants, artists)
    if not lexical_on(): return h
    I = _lex_index(artists)
    return h | np.array([any(_lex_match(_n(x), I) for x in str(v).split('|')) for v in kb_variants])
def image_entity_in_kb(kb_keys, kb_variants, artists):
    h = _image_entity_in_kb0(kb_keys, kb_variants, artists)
    if not lexical_on(): return h
    I = _lex_index([x for v in kb_variants for x in str(v).split('|')])
    cache = {}
    return h | np.array([cache.setdefault(a, _lex_match(_n(a), I)) for a in artists])
