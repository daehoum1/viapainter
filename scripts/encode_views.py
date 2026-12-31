"""Multi-view image embeddings with each VLM's own encoder (pool order).
views: 0 = standard preprocess (resize short side + center crop; = cached embedding),
       1 = whole image squashed to square (no crop), 2 = horizontal flip of view 0,
       3-6 = 2x2 tiles of the image resized (short side) to 2*S then center-cropped to 2S x 2S,
       7-15 = 3x3 tiles of the image resized to 3*S (WikiArt only is truly higher-res; MP100k is ~256px).
Output cache/views_<dataset>_<tag>.npz: E (N, V, D) float16."""
import sys, time, argparse
sys.path.insert(0, 'src')
import numpy as np, torch
from PIL import Image
from lab import Pool, TAGS

S = 224; NORM = None
def _init(norm):
    global NORM; NORM = norm
def _views(p):
    im = Image.open(p); im.draft('RGB', (3 * S, 3 * S)); im = im.convert('RGB')
    w, h = im.size; out = []
    def rs(img, s):  # resize short side to s, center crop s x s
        w, h = img.size; r = s / min(w, h)
        img = img.resize((max(s, round(w * r)), max(s, round(h * r))), Image.BICUBIC)
        w, h = img.size; l, t = (w - s) // 2, (h - s) // 2
        return img.crop((l, t, l + s, t + s))
    v0 = rs(im, S); out += [v0, im.resize((S, S), Image.BICUBIC), v0.transpose(Image.FLIP_LEFT_RIGHT)]
    for g in (2, 3):
        big = rs(im, g * S)
        out += [big.crop((j * S, i * S, (j + 1) * S, (i + 1) * S)) for i in range(g) for j in range(g)]
    a = np.stack([np.asarray(o, dtype=np.uint8) for o in out])  # V,S,S,3
    return a

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset'); ap.add_argument('--tag'); a = ap.parse_args()
    import open_clip, multiprocessing as mp
    name, pre = {'ViT-B-32_openai': ('ViT-B-32', 'openai'), 'ViT-B-32_metaclip_fullcc': ('ViT-B-32', 'metaclip_fullcc'),
                 'EVA02-B-16_merged2b_s8b_b131k': ('EVA02-B-16', 'merged2b_s8b_b131k'),
                 'ViT-B-16-SigLIP_webli': ('ViT-B-16-SigLIP', 'webli')}[a.tag]
    m, _, preprocess = open_clip.create_model_and_transforms(name, pretrained=pre, device='cuda'); m.eval()
    nt = [t for t in preprocess.transforms if type(t).__name__ == 'Normalize'][0]
    mean = torch.tensor(nt.mean, device='cuda').view(1, 3, 1, 1); std = torch.tensor(nt.std, device='cuda').view(1, 3, 1, 1)
    paths = Pool(a.dataset, TAGS[0]).paths(); E = []; t0 = time.time(); bs = 64
    with mp.get_context('fork').Pool(22) as pool:
        it = pool.imap(_views, paths, chunksize=8)
        for i in range(0, len(paths), bs):
            x = np.stack([next(it) for _ in range(min(bs, len(paths) - i))])  # B,V,S,S,3
            B, V = x.shape[:2]
            xt = torch.from_numpy(x).cuda().view(B * V, S, S, 3).permute(0, 3, 1, 2).float() / 255.
            xt = (xt - mean) / std
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                e = m.encode_image(xt).float()
            e = e / e.norm(dim=-1, keepdim=True)
            E.append(e.view(B, V, -1).cpu().numpy().astype(np.float16))
            if (i // bs) % 50 == 0: print(f'  {i}/{len(paths)} {time.time()-t0:.0f}s', flush=True)
    E = np.concatenate(E); np.savez(f'cache/views_{a.dataset}_{a.tag}.npz', E=E); print('saved', E.shape)
