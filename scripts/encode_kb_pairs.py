"""(painter, style) pair prompts: 'a {style} painting by {painter}' for every KB listing."""
import sys, json; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np, torch, open_clip
from lab import *; from encode_kb import MODELS
ds, draws = sys.argv[1], sys.argv[2].split(',')
cls = Pool(ds, TAGS[0]).class_names; pairs = []
for d in draws:
    kb = json.load(open(f'assets/artist_kb_{ds}_{d}.json'))['kb']
    for c, s in enumerate(cls): pairs += [(n, c) for n in kb[s]]
pairs = sorted(set(pairs)); print(ds, len(pairs), 'pairs')
TP = ['a {s} painting by {a}.', 'a {s} artwork by {a}.', '{a}, {s} painting.']
for tg, (mn, pt) in MODELS.items():
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn); E = 0
    with torch.no_grad():
        for tp in TP:
            es = []
            for i in range(0, len(pairs), 256):
                e = m.encode_text(tok([tp.format(s=cls[c], a=a) for a, c in pairs[i:i + 256]]).cuda()).float(); es.append(e / e.norm(dim=-1, keepdim=True))
            E = E + torch.cat(es)
    E = (E / E.norm(dim=-1, keepdim=True)).cpu().numpy(); Mo = np.eye(len(cls))[[c for _, c in pairs]]
    np.savez(f'cache/kbpair_{ds}_{"+".join(draws)}_{tg}.npz', E=E, M=Mo)
