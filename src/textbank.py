"""One text bank per (dataset, backbone): every text-side input any method needs, encoded with that
backbone's own text encoder so all methods see identical encoders.
  clf       : class-name classifier (ugsp's 5 templates + display names, as in CGPR/CEF/CAPR)
  scale     : the model's logit scale
  pE, pM    : painter KB (kbmix: union of 3 Sonnet-5 draws, map = 0.5 membership + 0.5 LLM distribution)
  pnames    : painter names (row order of pE)
  fE        : FICTITIOUS painters: first/last name tokens of KB painters re-paired at random (same pM rows)
  cgpr      : CGPR's filtered v3 concept phrases (raw encoding, as CGPR), cgpr_owner
  dclip_*   : DCLIP sentences '<cat>, which ...' (flattened) + owner
  cupl      : CuPL class embeddings (normalised mean of the class's sentences)
  waffle_s  : WaffleCLIP sentences for seed s (flattened, shared descriptors per class) + owner
  chils_*   : CHiLS sub-categories 'a {sub}, a type of {style} painting.' ensemble + owner
"""
import os, sys, json, re, unicodedata
import numpy as np, torch
sys.path.insert(0, './external/ugsp'); sys.path.insert(0, './external/llm_baselines')
ROOT = '.'
MODELS = {'ViT-B-32_openai': ('ViT-B-32', 'openai'), 'ViT-B-32_metaclip_fullcc': ('ViT-B-32', 'metaclip_fullcc'),
          'EVA02-B-16_merged2b_s8b_b131k': ('EVA02-B-16', 'merged2b_s8b_b131k'), 'ViT-B-16-SigLIP_webli': ('ViT-B-16-SigLIP', 'webli'),
          'ViT-L-14_openai': ('ViT-L-14', 'openai'), 'SO400M-SigLIP-384': ('ViT-SO400M-14-SigLIP-384', 'webli')}
PAINTER_TEMPL = ['a painting by {}.', 'an artwork by {}.', 'a famous painting by {}.', 'a work of art by the painter {}.']
CGPR_DICT = {'wikiart': './external/hyper/assets/style_concepts_v3_filtered.json',
             'mp100k': './external/hyper/assets/style_concepts_mp100k_v3_filtered.json'}
LLMB = './external/llm_baselines'

def class_names(ds):
    sys.path.insert(0, ROOT + '/src'); from lab import Pool, TAGS
    return Pool(ds, TAGS[0]).class_names

def fictitious(names, seed=0):
    rng = np.random.default_rng(seed)
    toks = [n.split() for n in names]
    firsts = [t[0] for t in toks if len(t) > 1]; lasts = [t[-1] for t in toks if len(t) > 1]
    real = {n.lower() for n in names}; out = []
    for t in toks:
        while True:
            f = f'{rng.choice(firsts)} {rng.choice(lasts)}'
            if f.lower() not in real: break
        out.append(f)
    return out

def build(ds, tag, class_names=None, kb_file=None):
    import open_clip
    from ugsp.clip_encoder import PROMPT_TEMPLATES, STYLE_DISPLAY_NAMES
    from rev_llm_baselines import make_descriptor_sentence, waffle_descriptors
    cn = class_names or globals()['class_names'](ds)
    mn, pt = MODELS[tag]
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
    def enc(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                e = m.encode_text(tok(list(texts[i:i + 256])).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out).cpu().numpy() if out else np.zeros((0, 1))
    def ens(templates, items):
        E = sum(enc([t.format(x) for x in items]) for t in templates); return E / np.linalg.norm(E, axis=1, keepdims=True)
    B = {}
    disp = [STYLE_DISPLAY_NAMES.get(c, c) for c in cn]
    B['clf'] = ens(PROMPT_TEMPLATES, disp); B['scale'] = np.float32(m.logit_scale.exp().item())
    kb = np.load(kb_file or f'{ROOT}/cache/kbmix_{ds}_U_ViT-B-32_openai.npz', allow_pickle=True)
    names = [str(n) for n in kb['names']]; B['pnames'] = np.array(names); B['pM'] = kb['M'].astype(np.float32)
    B['pE'] = ens(PAINTER_TEMPL, names); B['fnames'] = np.array(fictitious(names)); B['fE'] = ens(PAINTER_TEMPL, list(B['fnames']))
    if ds in CGPR_DICT:
        cd = json.load(open(CGPR_DICT[ds])); cd = cd.get('concepts', cd)
        ph, ow = [], []
        for c, s in enumerate(cn):
            for p in cd.get(s, []): ph.append(p); ow.append(c)
        B['cgpr'] = enc(ph); B['cgpr_owner'] = np.array(ow)
    if os.path.exists(f'{LLMB}/dclip_{ds}.json'):
        dcl = json.load(open(f'{LLMB}/dclip_{ds}.json')); cup = json.load(open(f'{LLMB}/cupl_{ds}.json'))
        names_cat = dcl['_meta']['category_strings']
        s, o = [], []
        for c, st in enumerate(cn):
            for d in dcl[st]: s.append(f'{names_cat[st]}, {make_descriptor_sentence(d)}'); o.append(c)
        B['dclip'] = enc(s); B['dclip_owner'] = np.array(o)
        B['cupl'] = np.stack([(lambda e: e / np.linalg.norm(e))(enc(cup[st]).mean(0)) for st in cn])
        dclip_plain = {st: dcl[st] for st in cn}
        for sd in (42, 43, 44, 45, 46):
            wd = waffle_descriptors({st: names_cat[st] for st in cn}, dclip_plain, sd)
            s, o = [], []
            for c, st in enumerate(cn):
                for d in wd: s.append(f'A photo of a {names_cat[st]}, {make_descriptor_sentence(d)}.'); o.append(c)
            B[f'waffle_{sd}'] = enc(s); B[f'waffle_{sd}_owner'] = np.array(o)
    chf = f'{ROOT}/assets/chils_kb_{ds}.json'
    if os.path.exists(chf):
        ch = json.load(open(chf))['kb']; items = [(sub, c) for c, s in enumerate(cn) for sub in ch[s]]
        TP = ['a {a}, a type of {s} painting.', 'a painting of {a}, a kind of {s}.', '{a} ({s}).']
        E = sum(enc([tp.format(a=a, s=cn[c]) for a, c in items]) for tp in TP)
        B['chils'] = E / np.linalg.norm(E, axis=1, keepdims=True); B['chils_owner'] = np.array([c for _, c in items])
    out = f'{ROOT}/cache/textbank/{ds}_{tag}.npz'; np.savez(out, **B); return out

def load(ds, tag):
    return dict(np.load(f'{ROOT}/cache/textbank/{ds}_{tag}.npz', allow_pickle=True))

if __name__ == '__main__':
    for ds in sys.argv[1].split(','):
        for tag in sys.argv[2].split(','):
            print(build(ds, tag), flush=True)


SEMART_TEMPL = {'school': ['a painting of the {c} school.', 'a {c} painting.', 'an artwork by a {c} painter.',
                           'a painting from the {c} school of art.', 'a famous {c} painting.'],
                'period': ['a painting from {a}-{b}.', 'a painting made between {a} and {b}.', 'an artwork created between {a} and {b}.',
                           'a painting from the period {a} to {b}.', 'a famous painting from {a}-{b}.']}

def build_semart(task, tag):
    """Text bank for a SemArt task (school / period): class prompts, painter KB (mix map), fictitious names, DCLIP, CuPL, Waffle."""
    import open_clip
    from rev_llm_baselines import make_descriptor_sentence, waffle_descriptors
    sys.path.insert(0, ROOT + '/scripts'); from encode_kb import norm
    cls = json.load(open(f'{ROOT}/data_semart/classes.json'))[task]; C = len(cls)
    mn, pt = MODELS[tag]
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
    def enc(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                e = m.encode_text(tok(list(texts[i:i + 256])).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out).cpu().numpy()
    B = {}
    E = sum(enc([t.format(c=c, a=c.split('-')[0], b=c.split('-')[-1]) for c in cls]) for t in SEMART_TEMPL[task])
    B['clf'] = E / np.linalg.norm(E, axis=1, keepdims=True); B['scale'] = np.float32(m.logit_scale.exp().item())
    kb = json.load(open(f'{ROOT}/assets/semart_kb_{task}.json'))
    names, key, cnt = [], {}, []
    for dr in ('d0', 'd1', 'd2'):
        for c, cl in enumerate(cls):
            for n in kb['kb'][dr][cl]:
                k = norm(n)
                if k not in key: key[k] = len(names); names.append(n); cnt.append(np.zeros(C))
                cnt[key[k]][c] += 1
    Mc = np.array(cnt); Md = np.zeros_like(Mc)
    for i, n in enumerate(names):
        r = kb['dist'].get(n)
        if isinstance(r, dict):
            for s, p in r.items():
                if s in cls:
                    try: Md[i, cls.index(s)] = float(p)
                    except (TypeError, ValueError): pass
        if Md[i].sum() < 1e-6: Md[i] = Mc[i] / Mc[i].sum()
    B['pM'] = (0.5 * Md / Md.sum(1, keepdims=True) + 0.5 * Mc / Mc.sum(1, keepdims=True)).astype(np.float32)
    B['pnames'] = np.array(names); B['pE'] = sum(enc([t.format(n) for n in names]) for t in PAINTER_TEMPL); B['pE'] /= np.linalg.norm(B['pE'], axis=1, keepdims=True)
    B['fnames'] = np.array(fictitious(names)); B['fE'] = sum(enc([t.format(n) for n in B['fnames']]) for t in PAINTER_TEMPL); B['fE'] /= np.linalg.norm(B['fE'], axis=1, keepdims=True)
    A = f'{ROOT}/assets/llm_baselines'
    dcl = json.load(open(f'{A}/dclip_semart_{task}.json')); cup = json.load(open(f'{A}/cupl_semart_{task}.json')); cat = dcl['_meta']['category_strings']
    s, o = [], []
    for c, cl in enumerate(cls):
        for d in dcl[cl]: s.append(f'{cat[cl]}, {make_descriptor_sentence(d)}'); o.append(c)
    B['dclip'] = enc(s); B['dclip_owner'] = np.array(o)
    B['cupl'] = np.stack([(lambda e: e / np.linalg.norm(e))(enc(cup[cl]).mean(0)) for cl in cls])
    for sd in (42, 43, 44, 45, 46):
        wd = waffle_descriptors({cl: cat[cl] for cl in cls}, {cl: dcl[cl] for cl in cls}, sd); s, o = [], []
        for c, cl in enumerate(cls):
            for d in wd: s.append(f'A photo of a {cat[cl]}, {make_descriptor_sentence(d)}.'); o.append(c)
        B[f'waffle_{sd}'] = enc(s); B[f'waffle_{sd}_owner'] = np.array(o)
    out = f'{ROOT}/cache/textbank/semart-{task}_{tag}.npz'; np.savez(out, **B); return out


WD_STYLES = ['High Renaissance', 'Impressionism', 'Dutch Golden Age', 'Romanticism', 'Mannerism', 'Baroque', 'Art Nouveau',
             'Rococo', 'Neoclassicism', 'Realism', 'Post-Impressionism']

def cgpr_filter_wdstyle(tags=('ViT-B-32_openai', 'ViT-B-32_metaclip_fullcc', 'EVA02-B-16_merged2b_s8b_b131k', 'ViT-B-16-SigLIP_webli')):
    """CGPR's own discriminability filter (hyper/scripts/filter_concepts.py): keep a phrase if its text embedding is,
    averaged over the four backbones, closer to its own style's class embedding than to any other (margin >= 0);
    keep at least one phrase per style."""
    import open_clip
    from ugsp.clip_encoder import PROMPT_TEMPLATES
    raw = json.load(open(f'{ROOT}/assets/wdstyle/cgpr_concepts_raw.json')); ph = [(p, s) for s in WD_STYLES for p in raw[s]]; marg = np.zeros(len(ph))
    for tag in tags:
        mn, pt = MODELS[tag]; m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
        with torch.no_grad():
            def enc(t): e = m.encode_text(tok(t).cuda()).float(); return (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
            A = sum(enc([tp.format(s) for s in WD_STYLES]) for tp in PROMPT_TEMPLATES); A /= np.linalg.norm(A, axis=1, keepdims=True)
            S = enc([p for p, _ in ph]) @ A.T
        own = np.array([WD_STYLES.index(s) for _, s in ph]); o = S[np.arange(len(ph)), own]; S[np.arange(len(ph)), own] = -9
        marg += (o - S.max(1)) / len(tags)
    keep = {}
    for c, s in enumerate(WD_STYLES):
        idx = [i for i, (_, st) in enumerate(ph) if st == s]; ok = [i for i in idx if marg[i] >= 0] or [max(idx, key=lambda i: marg[i])]
        keep[s] = [ph[i][0] for i in ok]
    json.dump(keep, open(f'{ROOT}/assets/wdstyle/cgpr_concepts_filtered.json', 'w'), indent=1, ensure_ascii=False)
    return keep

def build_wdstyle(tag):
    """Text bank for WD-Style: class prompts (CGPR/ugsp templates with the style names), painter KB (3 draws + distribution,
    0.5/0.5 map), fictitious names, CGPR concepts (filtered), DCLIP, CuPL, Waffle, CHiLS."""
    import open_clip
    from ugsp.clip_encoder import PROMPT_TEMPLATES
    from rev_llm_baselines import make_descriptor_sentence, waffle_descriptors
    sys.path.insert(0, ROOT + '/scripts'); from encode_kb import norm
    cls = WD_STYLES; C = len(cls); mn, pt = MODELS[tag]
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
    def enc(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                e = m.encode_text(tok(list(texts[i:i + 256])).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out).cpu().numpy()
    def ens(tps, items): E = sum(enc([t.format(x) for x in items]) for t in tps); return E / np.linalg.norm(E, axis=1, keepdims=True)
    B = {'clf': ens(PROMPT_TEMPLATES, cls), 'scale': np.float32(m.logit_scale.exp().item())}
    kb = json.load(open(f'{ROOT}/assets/wdstyle/painter_kb.json')); names, key, cnt = [], {}, []
    for dr in ('d0', 'd1', 'd2'):
        for c, s in enumerate(cls):
            for n in kb['kb'][dr][s]:
                k = norm(n)
                if k not in key: key[k] = len(names); names.append(n); cnt.append(np.zeros(C))
                cnt[key[k]][c] += 1
    Mc = np.array(cnt); Md = np.zeros_like(Mc)
    for i, n in enumerate(names):
        r = kb['dist'].get(n)
        if isinstance(r, dict):
            for s, p in r.items():
                if s in cls:
                    try: Md[i, cls.index(s)] = float(p)
                    except (TypeError, ValueError): pass
        if Md[i].sum() < 1e-6: Md[i] = Mc[i] / Mc[i].sum()
    B['pnames'] = np.array(names); B['pE'] = ens(PAINTER_TEMPL, names); B['pM'] = (0.5 * Mc / Mc.sum(1, keepdims=True) + 0.5 * Md / Md.sum(1, keepdims=True)).astype(np.float32)
    B['fnames'] = np.array(fictitious(names)); B['fE'] = ens(PAINTER_TEMPL, list(B['fnames']))
    np.savez(f'{ROOT}/cache/kb_wdstyle_U_{tag}.npz', E=B['pE'], M=Mc, names=np.array(names)); np.savez(f'{ROOT}/cache/kbdist_wdstyle_U_{tag}.npz', E=B['pE'], M=Md, names=np.array(names))
    cg = json.load(open(f'{ROOT}/assets/wdstyle/cgpr_concepts_filtered.json')); ph = [(p, c) for c, s in enumerate(cls) for p in cg[s]]
    B['cgpr'] = enc([p for p, _ in ph]); B['cgpr_owner'] = np.array([c for _, c in ph])
    dcl = json.load(open(f'{ROOT}/assets/wdstyle/dclip.json')); cup = json.load(open(f'{ROOT}/assets/wdstyle/cupl.json')); cat = dcl['_meta']['category_strings']
    s_, o_ = [], []
    for c, st in enumerate(cls):
        for d in dcl[st]: s_.append(f'{cat[st]}, {make_descriptor_sentence(d)}'); o_.append(c)
    B['dclip'] = enc(s_); B['dclip_owner'] = np.array(o_)
    B['cupl'] = np.stack([(lambda e: e / np.linalg.norm(e))(enc(cup[st]).mean(0)) for st in cls])
    for sd in (42, 43, 44, 45, 46):
        wd = waffle_descriptors({st: cat[st] for st in cls}, {st: dcl[st] for st in cls}, sd); s_, o_ = [], []
        for c, st in enumerate(cls):
            for d in wd: s_.append(f'A photo of a {cat[st]}, {make_descriptor_sentence(d)}.'); o_.append(c)
        B[f'waffle_{sd}'] = enc(s_); B[f'waffle_{sd}_owner'] = np.array(o_)
    ch = json.load(open(f'{ROOT}/assets/wdstyle/chils.json'))['kb']; items = [(sub, c) for c, s in enumerate(cls) for sub in ch[s]]
    TP = ['a {a}, a type of {s} painting.', 'a painting of {a}, a kind of {s}.', '{a} ({s}).']
    E = sum(enc([tp.format(a=a, s=cls[c]) for a, c in items]) for tp in TP); B['chils'] = E / np.linalg.norm(E, axis=1, keepdims=True); B['chils_owner'] = np.array([c for _, c in items])
    out = f'{ROOT}/cache/textbank/wdstyle_{tag}.npz'; np.savez(out, **B); return out
