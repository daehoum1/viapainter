"""Round-2 review (opening premise): how often do web alt-text captions name a painting style vs. a painter?
Corpus: DataComp CommonPool 'small' (12.8M raw Common Crawl image/alt-text pairs, the pool from which CLIP-style training
sets are filtered; mlfoundations/datacomp_small, CC-BY-4.0), text only.
Normalization: non-Latin scripts removed, ASCII-folded, lower-cased, non-alphanumerics -> space; matching on whole token sequences.
Style names: noun and adjective forms of the 27 WikiArt / MP100k / WD-Style classes (e.g. 'impressionism', 'impressionist';
'expressionism' not counted when preceded by 'abstract', 'impressionism' not when preceded by 'post'/'neo').
Painters: every name variant (>=2 tokens) of the entity-level painter KBs (WikiArt, MP100k, WD-Style); full names only, so
surname-only mentions ('Monet') are NOT counted -> the painter count is a lower bound.
Art-context captions: containing painting/painter/canvas/artwork/watercolor/fresco/museum/gallery (and plural forms).
-> results/an_caption_freq.csv (per style) and results/an_caption_freq.json (totals)"""
import sys, glob, re, json, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, pyarrow.parquet as pq
from unidecode import unidecode
from multiprocessing import Pool as MP
_NONLATIN = re.compile(r'[^\u0000-\u024f]')   # drop non-Latin scripts before ASCII folding (else e.g. Chinese text folds to 'li shan')
def norm(s): return ' '.join(re.sub(r'[^a-z0-9]+', ' ', unidecode(_NONLATIN.sub(' ', str(s))).lower()).split())
W = lambda *xs: [tuple(x.split()) for x in xs]
STYLE = {'Abstract Expressionism': W('abstract expressionism', 'abstract expressionist', 'abstract expressionists'),
         'Art Informel': W('art informel', 'tachisme', 'tachism'), 'Art Nouveau': W('art nouveau', 'jugendstil'),
         'Baroque': W('baroque'), 'Cubism': W('cubism', 'cubist', 'cubists'), 'Early Renaissance': W('early renaissance'),
         'Expressionism': W('expressionism', 'expressionist', 'expressionists'), 'High Renaissance': W('high renaissance'),
         'Impressionism': W('impressionism', 'impressionist', 'impressionists'), 'Italian Renaissance': W('italian renaissance'),
         'Mannerism': W('mannerism', 'mannerist'), 'Minimalism': W('minimalism', 'minimalist', 'minimal art'),
         'Naive Art': W('naive art', 'naif art', 'primitivism'), 'Neoclassicism': W('neoclassicism', 'neoclassical', 'neo classical', 'neo classicism'),
         'Northern Renaissance': W('northern renaissance'), 'Pointillism': W('pointillism', 'pointillist'), 'Pop Art': W('pop art'),
         'Post-Impressionism': W('post impressionism', 'post impressionist', 'postimpressionism', 'postimpressionist'),
         'Realism': W('realism', 'realist'), 'Rococo': W('rococo'), 'Romanticism': W('romanticism'), 'Surrealism': W('surrealism', 'surrealist'),
         'Symbolism': W('symbolism', 'symbolist'), 'Ukiyo-e': W('ukiyo e', 'ukiyoe'), 'Dutch Golden Age': W('dutch golden age')}
EXCL = {('expressionism',): {'abstract'}, ('expressionist',): {'abstract'}, ('expressionists',): {'abstract'},
        ('impressionism',): {'post', 'neo'}, ('impressionist',): {'post', 'neo'}, ('impressionists',): {'post', 'neo'}}
ART = {'painting', 'paintings', 'painter', 'painters', 'canvas', 'artwork', 'artworks', 'watercolor', 'watercolour', 'fresco', 'museum', 'gallery'}
PHR = {p: s for s, ps in STYLE.items() for p in ps}
def painters():
    import textbank
    out = {}
    for ds in ('wikiart', 'mp100k', 'wdstyle'):
        B = textbank.load(ds, 'ViT-B-32_openai')
        for k, v in zip(B['pkeys'], B['pvariants']):
            for n in str(v).split('|'):
                t = tuple(norm(n.split('(')[0]).split())
                if len(t) >= 2: out[t] = str(k)
    return out
PAINT = None
def scan(f):
    global PAINT
    if PAINT is None: PAINT = painters()
    txt = pq.read_table(f, columns=['text']).column('text').to_pylist()
    n = art = 0; c = dict(style=0, painter=0, style_art=0, painter_art=0)
    per_s, per_s_art, per_p, per_p_art = {}, {}, {}, {}; samp = []; rng = np.random.default_rng(len(f))
    for s in txt:
        tok = norm(s).split()
        if not tok: continue
        n += 1; isart = bool(ART.intersection(tok)); art += isart
        found_s, found_p = set(), set()
        for L in (1, 2, 3):
            for i in range(len(tok) - L + 1):
                g = tuple(tok[i:i + L])
                if g in PHR and not (i > 0 and tok[i - 1] in EXCL.get(g, ())): found_s.add(PHR[g])
                if L >= 2 and g in PAINT: found_p.add(PAINT[g])
        for i in range(len(tok) - 3):
            g = tuple(tok[i:i + 4])
            if g in PAINT: found_p.add(PAINT[g])
        if found_s: c['style'] += 1; c['style_art'] += isart
        if found_p: c['painter'] += 1; c['painter_art'] += isart
        for x in found_s: per_s[x] = per_s.get(x, 0) + 1; per_s_art[x] = per_s_art.get(x, 0) + isart
        for x in found_p: per_p[x] = per_p.get(x, 0) + 1; per_p_art[x] = per_p_art.get(x, 0) + isart
        if found_p and rng.random() < 0.004: samp.append((s, sorted(found_p), isart))
    return dict(n=n, art=art, **c), per_s, per_s_art, (per_p, per_p_art, samp)
if __name__ == '__main__':
    fs = sorted(glob.glob('cache/laion/dc_*.parquet'))
    with MP(min(16, len(fs))) as P: R = P.map(scan, fs)
    tot = {k: sum(r[0][k] for r in R) for k in R[0][0]}; tot['shards'] = len(fs)
    ps, psa, pp, ppa, samp = {}, {}, {}, {}, []
    for _, a, b, (c, ca, sm) in R:
        for k, v in a.items(): ps[k] = ps.get(k, 0) + v
        for k, v in b.items(): psa[k] = psa.get(k, 0) + v
        for k, v in c.items(): pp[k] = pp.get(k, 0) + v
        for k, v in ca.items(): ppa[k] = ppa.get(k, 0) + v
        samp += sm
    json.dump(samp, open('results/an_caption_freq_sample.json', 'w'), indent=0, ensure_ascii=False)
    import textbank
    rows = []
    for ds in ('wikiart', 'mp100k'):
        B = textbank.load(ds, 'ViT-B-32_openai'); cls = textbank.class_names(ds)
        for j, cname in enumerate(cls):
            key = {'Art Nouveau Modern': 'Art Nouveau', 'Art Nouveau (Modern)': 'Art Nouveau', 'Post Impressionism': 'Post-Impressionism',
                   'Mannerism (Late Renaissance)': 'Mannerism', 'Naïve Art (Primitivism)': 'Naive Art'}.get(cname, cname)
            mem = [str(k) for k, m in zip(B['pkeys'], B['pMc'][:, j]) if m > 0]
            rows.append(dict(dataset=ds, style=cname, style_captions=ps.get(key, 0), style_captions_art=psa.get(key, 0),
                             n_listed_painters=len(mem),
                             painters_mentioned=sum(pp.get(k, 0) > 0 for k in mem), painter_mentions_sum=sum(pp.get(k, 0) for k in mem),
                             painter_mentions_art=sum(ppa.get(k, 0) for k in mem)))
    df = pd.DataFrame(rows); df.to_csv('results/an_caption_freq.csv', index=False)
    tot['painters_with_mention'] = sum(v > 0 for v in pp.values()); tot['n_painter_entities'] = len(set(painters().values()))
    top = sorted(pp.items(), key=lambda x: -x[1])[:15]; tot['top_painters'] = top
    json.dump(tot, open('results/an_caption_freq.json', 'w'), indent=1); print(json.dumps(tot, indent=1)); print(df.to_string())
