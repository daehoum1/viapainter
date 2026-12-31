"""Round-3 review (R1-1): make the 'every benchmark painter removed' control auditable.
For the KB of each dataset, starting from the entity-level removal used in the paper (Wikidata QID + string rules; every
WikiArt/MP100k artist, 1,731 names), we
  1. report how many dataset artists resolve to a QID and how many KB entities are removed by QID vs. by string rules only;
  2. search the REMAINING KB (every name variant of every entity) for residual matches with any dataset artist under
     progressively looser lexical rules (ASCII-folded, lower-cased):
       exact      normalized full name equal
       tokens     same set of name tokens (order-free), e.g. 'gogh vincent van'
       initial    same surname and same first initial ('v. van gogh')
       contain    one full name (>=2 tokens) contained in the other as a token sequence ('van gogh' in 'vincent van gogh')
       fuzzy      rapidfuzz token_sort_ratio >= 90 (spelling / transliteration variants)
       surname    same last token (very conservative: also removes unrelated painters sharing a surname)
  3. re-run ViaPainter (inductive and full, 5 seeds, same selection) with the KB after removing, in addition, every
     entity flagged by exact..fuzzy ('lexical') and by exact..surname ('surname').
usage: exp_removal_audit.py <ds> <tag>  -> results/exp_removal_audit/<ds>_<tag>.csv (+ _audit.json, _residual.json)"""
import sys, os, json, re; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
from rapidfuzz import fuzz, process
from lab import SEEDS, SHORT
import data, textbank, zoo, entities, names
ds, tag = sys.argv[1], sys.argv[2]; os.makedirs('results/exp_removal_audit', exist_ok=True)
X, Y, y, splits, _ = data.pool(ds, tag); B = textbank.load(ds, tag)
pE, pM, pk, pv = B['pE'], B['pM'], B['pkeys'], B['pvariants']
allart = sorted(set(json.load(open('results/all_dataset_artists.json'))))
E = entities.ent()
# ---- 1. resolution and removal accounting
art_q = {a: entities.key(a) for a in allart}
resolved = sum(not str(q).startswith('s:') for q in art_q.values())
by_qid = np.array([k in set(art_q.values()) for k in pk])
by_str = entities.kb_entity_hits(pk, pv, allart) & ~by_qid
removed = by_qid | by_str
# ---- 2. residual search on the remaining KB
N = lambda s: re.sub(r'\s+', ' ', names.norm(s)).strip()
A = [N(a) for a in allart]; A = [a for a in A if a]
Aset = set(A); Atok = {frozenset(a.split()) for a in A if len(a.split()) > 1}
Ainit = {(a.split()[0][0], a.split()[-1]) for a in A if len(a.split()) > 1}
Asur = {a.split()[-1] for a in A if len(a.split()[-1]) > 2}
def rules(v):
    t = v.split(); hit = {}
    hit['exact'] = v in Aset
    hit['tokens'] = len(t) > 1 and frozenset(t) in Atok
    hit['initial'] = len(t) > 1 and (t[0][0], t[-1]) in Ainit
    hit['contain'] = len(t) > 1 and any((' ' + a + ' ') in (' ' + v + ' ') or ((' ' + v + ' ') in (' ' + a + ' ') and len(v.split()) > 1) for a in A if len(a.split()) > 1)
    m = process.extractOne(v, A, scorer=fuzz.token_sort_ratio, score_cutoff=90)
    hit['fuzzy'] = m is not None; hit['_fuzzy_match'] = m[0] if m else None
    hit['surname'] = len(t[-1]) > 2 and t[-1] in Asur if t else False
    return hit
RULES = ['exact', 'tokens', 'initial', 'contain', 'fuzzy', 'surname']
flags = {r: np.zeros(len(pk), bool) for r in RULES}; residual = []
for i in np.where(~removed)[0]:
    for v in str(pv[i]).split('|'):
        h = rules(N(v.split('(')[0]))
        for r in RULES:
            if h[r]: flags[r][i] = True
        if any(h[r] for r in RULES[:5]): residual.append(dict(kb=str(pv[i]), key=str(pk[i]), **{r: bool(h[r]) for r in RULES[:5]}, match=h['_fuzzy_match']))
lexical = removed | flags['exact'] | flags['tokens'] | flags['initial'] | flags['contain'] | flags['fuzzy']
surname = lexical | flags['surname']
audit = dict(dataset=ds, dataset_artists=len(allart), artists_resolved=resolved, kb_entities=len(pk), removed_by_qid=int(by_qid.sum()),
             removed_by_string_only=int(by_str.sum()), kb_after_entity_removal=int((~removed).sum()),
             **{f'residual_{r}': int(flags[r].sum()) for r in RULES}, kb_after_lexical=int((~lexical).sum()), kb_after_surname=int((~surname).sum()))
print(json.dumps(audit), flush=True)
json.dump(audit, open(f'results/exp_removal_audit/{ds}_{tag}_audit.json', 'w'), indent=1)
json.dump(residual, open(f'results/exp_removal_audit/{ds}_{tag}_residual.json', 'w'), indent=1, ensure_ascii=False)
# ---- 3. re-run with the extended removals
V = {'entity removal (paper)': ~removed, 'entity + lexical removal': ~lexical, 'entity + lexical + surname removal': ~surname}
rows = []
for s in SEEDS:
    v, t = splits[s]
    for lab, keep in V.items():
        for mode in ('ind', 'full'):
            cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
            g = None if mode == 'full' else dict(zoo.pipeline.GRID_V2, alpha=(0.0,), sk=(0,))
            cfg, b, t1 = zoo.ours_select(cV, y[v], cT, y[t], 'bacc', grid=g, probe=zoo.PROBES if mode == 'full' else (0,),
                                         EM=(pE[keep], pM[keep]), key=lab)
            rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), seed=s, variant=lab, mode=mode, kb_size=int(keep.sum()), bacc=b, top1=t1, cfg=json.dumps(cfg)))
            print(ds, SHORT.get(tag, tag), s, lab, mode, f'{100*b:.2f}', flush=True)
    pd.DataFrame(rows).to_csv(f'results/exp_removal_audit/{ds}_{tag}.csv', index=False)
