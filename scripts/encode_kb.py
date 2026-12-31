"""Encode the LLM artist KB with each backbone's text encoder.
cache/kb_<ds>_<draw>_<tag>.npz: E (A, D) prompt-ensembled artist embeddings, M (A, C) artist->style counts, names."""
import sys, json, unicodedata, re
sys.path.insert(0, 'src')
import numpy as np, torch, open_clip
from lab import *
MODELS = {'ViT-B-32_openai': ('ViT-B-32', 'openai'), 'ViT-B-32_metaclip_fullcc': ('ViT-B-32', 'metaclip_fullcc'),
          'EVA02-B-16_merged2b_s8b_b131k': ('EVA02-B-16', 'merged2b_s8b_b131k'), 'ViT-B-16-SigLIP_webli': ('ViT-B-16-SigLIP', 'webli')}
TEMPL = ['a painting by {}.', 'an artwork by {}.', 'a famous painting by {}.', 'a work of art by the painter {}.']
def norm(n): return re.sub(r'[^a-z ]', '', unicodedata.normalize('NFKD', n).encode('ascii', 'ignore').decode().lower().replace('-', ' ')).strip()
def load_kb(ds, draw):
    cls = Pool(ds, TAGS[0]).class_names; names, key = [], {}; rows = []
    for c, style in enumerate(cls):
      for d in draw.split('+'):
        kb = json.load(open(f'assets/artist_kb_{ds}_{d}.json'))['kb']
        for r, n in enumerate(kb[style]):
            k = norm(n)
            if k not in key: key[k] = len(names); names.append(n); rows.append(np.zeros(len(cls)))
            rows[key[k]][c] += 1
    return names, np.array(rows)
if __name__ == '__main__':
    ds, draw = sys.argv[1], sys.argv[2]
    names, M = load_kb(ds, draw); print(ds, draw, 'unique artists', len(names), 'multi-style', int((M.sum(1) > 1).sum()))
    for tg, (mn, pt) in MODELS.items():
        m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
        E = 0
        with torch.no_grad():
            for tp in TEMPL:
                es = []
                for i in range(0, len(names), 256):
                    e = m.encode_text(tok([tp.format(n) for n in names[i:i + 256]]).cuda()).float(); es.append(e / e.norm(dim=-1, keepdim=True))
                E = E + torch.cat(es)
        E = (E / E.norm(dim=-1, keepdim=True)).cpu().numpy()
        np.savez(f'cache/kb_{ds}_{draw}_{tg}.npz', E=E, M=M, names=np.array(names))
