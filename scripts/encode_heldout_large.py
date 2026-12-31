"""Encode the held-out (original train) split with a large open_clip model; same preprocessing as encode_large.py."""
import sys, time; sys.path.insert(0, 'src')
import numpy as np, torch, open_clip, multiprocessing as mp
from PIL import Image
import data, textbank
name, pre, tag = sys.argv[1], sys.argv[2], sys.argv[3]
m, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre, device='cuda'); m.eval()
def load(p):
    im = Image.open(p); im.draft('RGB', (448, 448)); return preprocess(im.convert('RGB')).numpy().astype(np.float16)
for ds in sys.argv[4].split(','):
    meta = np.load(f'{data.CAPR_TRAIN}/{ds}/{data.TAGS[0]}.npz', allow_pickle=True)
    paths = [f'{data.IMG_ROOT[ds]}/{f}' for f in meta['filenames']]; X = []; t0 = time.time()
    with mp.get_context('fork').Pool(22) as pool:
        it = pool.imap(load, paths, chunksize=16)
        for i in range(0, len(paths), 128):
            x = torch.from_numpy(np.stack([next(it) for _ in range(min(128, len(paths) - i))])).cuda().float()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                e = m.encode_image(x).float()
            X.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    X = np.concatenate(X); B = textbank.load(ds, tag)
    z = float(B['scale']) * X @ B['clf'].T; z -= z.max(1, keepdims=True); Y = np.exp(z); Y /= Y.sum(1, keepdims=True)
    np.savez(f'cache/heldout_large_{ds}_{tag}.npz', X=X, Y=Y.astype(np.float32)); print(ds, tag, X.shape, f'{time.time()-t0:.0f}s', flush=True)
