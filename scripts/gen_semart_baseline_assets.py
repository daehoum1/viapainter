"""CHiLS sub-categories and CGPR concept phrases for the SemArt school / period tasks, with each method's own prompt and only
the class noun adapted (as for the painter KB and the DCLIP / CuPL descriptors of SemArt):
  school 'Dutch'      -> 'Dutch school'               period '1301-1350' -> 'period 1301-1350'
CGPR phrases are filtered with CGPR's own discriminability rule (margin >= 0 to the class embeddings, averaged over the four
base backbones; at least one phrase per class). Then the encodings are added to the existing SemArt text banks.
usage: gen_semart_baseline_assets.py -> assets/semart_{chils,cgpr}_{task}.json; adds chils/cgpr keys to cache/textbank/semart-*"""
import sys, os, json, glob
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts'); sys.path.insert(0, './external/hyper/scripts')
import numpy as np, torch
import gen_chils_kb as H, generate_style_concepts as CG
from gen_wdstyle_assets_core import claude, slug
import textbank
CLS = json.load(open('data_semart/classes.json'))
DISP = {'school': lambda c: f'{c} school', 'period': lambda c: f'period {c}'}
RAW = 'assets/llm_raw/semart_baselines'; os.makedirs(RAW, exist_ok=True)
BASE = ('ViT-B-32_openai', 'ViT-B-32_metaclip_fullcc', 'EVA02-B-16_merged2b_s8b_b131k', 'ViT-B-16-SigLIP_webli')
import open_clip
def encoder(tag):
    mn, pt = textbank.MODELS[tag]; m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
    def enc(texts):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 256):
                e = m.encode_text(tok(list(texts[i:i + 256])).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
        return torch.cat(out).cpu().numpy()
    return enc
for task, cls in CLS.items():
    disp = {c: DISP[task](c) for c in cls}
    ch = {c: H_ for c in cls for H_ in [claude(H.SYSTEM, H.PROMPT.format(n=40, style=disp[c]), f'{RAW}/chils_{task}_{slug(c)}.json', r'\[.*\]')]}
    json.dump({'prompt': H.PROMPT, 'display': disp, 'kb': ch}, open(f'assets/semart_chils_{task}.json', 'w'), indent=1, ensure_ascii=False)
    cg = {c: claude(CG.SYSTEM_PROMPT, CG.PROMPT_TEMPLATE.format(display_name=disp[c]), f'{RAW}/cgpr_{task}_{slug(c)}.json', r'\[.*\]') for c in cls}
    ph = [(p, c) for c in cls for p in cg[c]]; marg = np.zeros(len(ph))
    for tag in BASE:
        enc = encoder(tag)
        A = sum(enc([t.format(c=c, a=c.split('-')[0], b=c.split('-')[-1]) for c in cls]) for t in textbank.SEMART_TEMPL[task]); A /= np.linalg.norm(A, axis=1, keepdims=True)
        S = enc([p for p, _ in ph]) @ A.T; own = np.array([cls.index(c) for _, c in ph]); o = S[np.arange(len(ph)), own].copy(); S[np.arange(len(ph)), own] = -9
        marg += (o - S.max(1)) / len(BASE)
    keep = {}
    for c in cls:
        idx = [i for i, (_, cc) in enumerate(ph) if cc == c]; ok = [i for i in idx if marg[i] >= 0] or [max(idx, key=lambda i: marg[i])]
        keep[c] = [ph[i][0] for i in ok]
    json.dump({'prompt': CG.PROMPT_TEMPLATE, 'display': disp, 'raw': cg, 'filtered': keep}, open(f'assets/semart_cgpr_{task}.json', 'w'), indent=1, ensure_ascii=False)
    print(task, 'chils', sum(len(v) for v in ch.values()), 'cgpr raw', len(ph), 'kept', sum(len(v) for v in keep.values()), flush=True)
    TP = ['a {a}, a type of {s} painting.', 'a painting of {a}, a kind of {s}.', '{a} ({s}).']
    for f in sorted(glob.glob(f'cache/textbank/semart-{task}_*.npz')):
        tag = f.split(f'semart-{task}_')[1][:-4]; enc = encoder(tag); B = dict(np.load(f, allow_pickle=True))
        items = [(a, cls.index(c)) for c in cls for a in ch[c]]
        E = sum(enc([tp.format(a=a, s=disp[cls[k]]) for a, k in items]) for tp in TP); B['chils'] = E / np.linalg.norm(E, axis=1, keepdims=True); B['chils_owner'] = np.array([k for _, k in items])
        php = [(p, cls.index(c)) for c in cls for p in keep[c]]; B['cgpr'] = enc([p for p, _ in php]); B['cgpr_owner'] = np.array([k for _, k in php])
        np.savez(f, **B); print('  bank', tag, flush=True)
