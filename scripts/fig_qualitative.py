"""Qualitative figure, deterministic selection (WikiArt, CLIP B/32, seed 42 test partition, inductive ViaPainter
with its validation-selected (tau, lambda)):
 row A  corrected, and the VLM's top-1 KB painter IS the true painter        -> 3 images, largest gain in p(true), distinct styles
 row B  corrected, the true painter is NOT in the KB (association only)      -> 3 images, same rule
 row C  broken (vanilla right, ViaPainter wrong)                             -> 2 images, largest loss
Shows the image, true / vanilla / ViaPainter style and the three most resembled KB painters with their top style.
Only works whose filename carries a creation year <= 1890 are eligible, so that every reproduced image is old enough to be
in the public domain, and only two-dimensional works are eligible (filenames naming a sculpture, relief, bronze, marble, statue,
bust, terracotta or carving are excluded), because a photograph of a three-dimensional work can carry the photographer's own
copyright (both rules are applied before ranking, not after looking at the result)."""
import sys, json; sys.path.insert(0, 'src')
import numpy as np, torch, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
import data, textbank, zoo, names, entities
from lab import Pool, TAGS
ds, tag, s = 'wikiart', TAGS[0], 42
X, Y, y, sp, A = data.pool(ds, tag); B = textbank.load(ds, tag); paths = Pool(ds, tag).paths(); cn = Pool(ds, tag).class_names
v, t = sp[s]; cV, cT = zoo.Ctx(X[v], Y[v], B, s), zoo.Ctx(X[t], Y[t], B, s)
cfg, b, _ = zoo.run('Ours (inductive)', cV, y[v], cT, y[t]); print('cfg', cfg, 'test bAcc', b)
S = zoo.ours(cT, cfg); P0 = Y[t]; yt = y[t]; At = A[t]
M = B['pM'] / B['pM'].sum(1, keepdims=True); sim = X[t] @ B['pE'].T; top = np.argsort(-sim, 1)[:, :3]
inkb = entities.image_entity_in_kb(B['pkeys'], B['pvariants'], At)
hit = np.array([B['pkeys'][top[i, 0]] == entities.key(At[i]) for i in range(len(t))])
gain = S[np.arange(len(t)), yt] - P0[np.arange(len(t)), yt]
import re
def year(p):
    ys = [int(z) for z in re.findall(r'(?<!\d)(1[0-9]{3})(?!\d)', p.split('/')[-1])]
    return min(ys) if ys else 9999
FLAT = re.compile(r'sculpt|relief|bronze|marble|statue|bust|terracotta|carving|carved')
old = np.array([year(paths[i]) <= 1890 and not FLAT.search(paths[i].split('/')[-1].lower()) for i in t])
fixed = (P0.argmax(1) != yt) & (S.argmax(1) == yt) & old; broke = (P0.argmax(1) == yt) & (S.argmax(1) != yt) & old
def pick(mask, order, k):
    out, used = [], set()
    for i in order:
        if mask[i] and yt[i] not in used: out.append(i); used.add(yt[i])
        if len(out) == k: break
    return out
rows = [('Painter recognized', pick(fixed & hit, np.argsort(-gain), 3)),
        ('Painter not in KB', pick(fixed & ~inkb, np.argsort(-gain), 3)),
        ('Failure', pick(broke, np.argsort(gain), 3))]
short = lambda c: c.replace('Northern Renaissance', 'N. Renaissance').replace('Italian Renaissance', 'It. Renaissance').replace('Abstract Expressionism', 'Abstr. Expr.').replace('Impressionism', 'Impression.') if len(c) > 13 else c.replace('Northern Renaissance', 'N. Renaissance').replace('Art Nouveau Modern', 'Art Nouveau').replace('Post Impressionism', 'Post-Impr.')
fig, ax = plt.subplots(3, 3, figsize=(7.2, 6.4)); rec = []
for r, (title, idx) in enumerate(rows):
    for c in range(3):
        a = ax[r, c]; a.axis('off')
        if c >= len(idx): continue
        i = idx[c]; im = Image.open(paths[t[i]]).convert('RGB'); w, h = im.size; sq = min(w, h)
        im = im.crop(((w - sq) // 2, (h - sq) // 2, (w - sq) // 2 + sq, (h - sq) // 2 + sq)).resize((320, 320)); a.imshow(im)
        def clean(n):
            z = re.sub(r' *\(.*?\)', '', str(n)).strip()
            if len(z) <= 16: return z
            t = z.split(); z = t[0][0] + '. ' + ' '.join(t[1:]) if len(t) > 1 else z   # initial + surname, e.g. 'T. Gericault'
            return z if len(z) <= 21 else z[:20] + '.'
        painters = [clean(B['pnames'][j]) + ' (' + short(cn[int(M[j].argmax())]) + ')' for j in top[i][:2]]
        txt = (f'True: {short(cn[yt[i]])}\n{short(cn[P0[i].argmax()])} \u2192 {short(cn[S[i].argmax()])}\n' + '\n'.join(p for p in painters))
        a.text(0.0, -0.03, txt, transform=a.transAxes, fontsize=7.8, va='top', ha='left', family='DejaVu Sans', linespacing=1.2)
        rec.append(dict(row=title, file=paths[t[i]].split('/')[-1], painter=At[i], true=cn[yt[i]], vanilla=cn[P0[i].argmax()], ours=cn[S[i].argmax()], top_painters=[str(B['pnames'][j]) for j in top[i]]))
    ax[r, 0].text(-0.07, 0.5, title, transform=ax[r, 0].transAxes, rotation=90, va='center', ha='right', fontsize=9, weight='bold')
plt.subplots_adjust(hspace=0.62, wspace=0.2)
plt.savefig('paper/figures/qualitative.pdf', bbox_inches='tight'); plt.savefig('results/qualitative.png', dpi=110, bbox_inches='tight')
json.dump(rec, open('results/qualitative_selection.json', 'w'), indent=1); print(json.dumps(rec, indent=0)[:2500])
