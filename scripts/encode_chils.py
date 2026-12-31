"""Encode CHiLS subcategory KB: 'a {sub}, a type of {style} painting.' -> same (E, M) interface as the painter KB."""
import sys, json; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
import numpy as np, torch, open_clip
from lab import *; from encode_kb import MODELS
ds = sys.argv[1]; cls = Pool(ds, TAGS[0]).class_names; kb = json.load(open(f'assets/chils_kb_{ds}.json'))['kb']
items = [(sub, c) for c, s in enumerate(cls) for sub in kb[s]]
TP = ['a {a}, a type of {s} painting.', 'a painting of {a}, a kind of {s}.', '{a} ({s}).']
for tg, (mn, pt) in MODELS.items():
    m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn); E = 0
    with torch.no_grad():
        for tp in TP:
            es = []
            for i in range(0, len(items), 256):
                e = m.encode_text(tok([tp.format(a=a, s=cls[c]) for a, c in items[i:i + 256]]).cuda()).float(); es.append(e / e.norm(dim=-1, keepdim=True))
            E = E + torch.cat(es)
    E = (E / E.norm(dim=-1, keepdim=True)).cpu().numpy()
    np.savez(f'cache/chils_{ds}_S_{tg}.npz', E=E, M=np.eye(len(cls))[[c for _, c in items]], names=np.array([a for a, _ in items]))
print(ds, len(items))
