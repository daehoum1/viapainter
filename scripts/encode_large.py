"""Larger backbone check: encode the pool with an extra open_clip model (standard preprocess, pool order),
build the class-name classifier exactly as ugsp does (5 templates, display names), vanilla scores,
and the kbmix painter KB text embeddings. -> cache/large_<ds>_<tag>.npz"""
import sys, time; sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts'); sys.path.insert(0, './external/ugsp')
import numpy as np, torch, open_clip, multiprocessing as mp
from PIL import Image
from lab import *
from encode_kb import TEMPL
from ugsp.clip_encoder import PROMPT_TEMPLATES, STYLE_DISPLAY_NAMES
name, pre, tag = sys.argv[1], sys.argv[2], sys.argv[3]
m, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(name)
_TF = preprocess
def load(p):
    im = Image.open(p); im.draft('RGB', (448, 448)); return _TF(im.convert('RGB')).numpy().astype(np.float16)
def enc_text(texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            e = m.encode_text(tok(texts[i:i + 256]).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
    return torch.cat(out)
for ds in DATASETS:
    P = Pool(ds, TAGS[0]); paths = P.paths(); X = []; t0 = time.time()
    with mp.get_context('fork').Pool(22) as pool:
        it = pool.imap(load, paths, chunksize=16)
        for i in range(0, len(paths), 128):
            x = torch.from_numpy(np.stack([next(it) for _ in range(min(128, len(paths) - i))])).cuda().float()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                e = m.encode_image(x).float()
            X.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    X = np.concatenate(X); print(ds, X.shape, f'{time.time()-t0:.0f}s', flush=True)
    names = [STYLE_DISPLAY_NAMES.get(c, c) for c in P.class_names]
    clf = sum(enc_text([tp.format(n) for n in names]) for tp in PROMPT_TEMPLATES); clf = (clf / clf.norm(dim=-1, keepdim=True)).cpu().numpy()
    scale = m.logit_scale.exp().item(); z = scale * X @ clf.T; z -= z.max(1, keepdims=True); Y = np.exp(z); Y /= Y.sum(1, keepdims=True)
    kb = np.load(f'cache/kbmix_{ds}_U_{TAGS[0]}.npz', allow_pickle=True); pn = [str(n) for n in kb['names']]
    E = sum(enc_text([tp.format(n) for n in pn]) for tp in TEMPL); E = (E / E.norm(dim=-1, keepdim=True)).cpu().numpy()
    np.savez(f'cache/large_{ds}_{tag}.npz', X=X, Y=Y.astype(np.float32), clf=clf, E=E, M=kb['M'])
    print(ds, tag, 'vanilla pool bAcc %.2f' % (100 * metrics(P.labels, Y.argmax(1), P.C)['bacc']), flush=True)
