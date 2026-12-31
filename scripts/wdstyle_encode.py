"""Encode all WD-Style images with each backbone (standard open_clip preprocess). -> cache/semart_<tag>.npz (X)"""
import sys, time; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch, open_clip, multiprocessing as mp
from PIL import Image
from textbank import MODELS
d = pd.read_csv('data_wdstyle/meta.csv'); paths = list(d.path)
for tag in sys.argv[1].split(','):
    mn, pt = MODELS[tag]; m, _, pre = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval()
    def load(p, pre=pre):
        im = Image.open(p); im.draft('RGB', (448, 448)); return pre(im.convert('RGB')).numpy().astype(np.float16)
    X = []; t0 = time.time()
    with mp.get_context('fork').Pool(22) as pool:
        it = pool.imap(load, paths, chunksize=16)
        for i in range(0, len(paths), 128):
            x = torch.from_numpy(np.stack([next(it) for _ in range(min(128, len(paths) - i))])).cuda().float()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                e = m.encode_image(x).float()
            X.append((e / e.norm(dim=-1, keepdim=True)).cpu().numpy())
    np.savez(f'cache/wdstyle_img_{tag}.npz', X=np.concatenate(X)); print(tag, f'{time.time()-t0:.0f}s', flush=True)
