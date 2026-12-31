"""Encode candidate style features for the pooled images (pool order of lab.Pool).

--model openclip:<name>:<pretrained>  -> final embedding + per-layer CLS / patch-mean / patch-std
--model dinov2                         -> DINOv2 ViT-B/14 CLS + patch mean/std (last and mid layers)
--model vgg                            -> VGG19 channel mean/std (AdaIN statistics) at relu1_1..relu5_1
Output: cache/feat_<dataset>_<key>.npz (float16).
"""
import sys, os, argparse, time
sys.path.insert(0, 'src')
import numpy as np, torch
torch.multiprocessing.set_sharing_strategy('file_system')
from PIL import Image
from lab import Pool, TAGS

class DS(torch.utils.data.Dataset):
    def __init__(self, paths, tf, draft=448):
        self.p, self.tf, self.draft = paths, tf, draft
    def __len__(self): return len(self.p)
    def __getitem__(self, i):
        im = Image.open(self.p[i])
        if self.draft: im.draft('RGB', (self.draft, self.draft))
        return self.tf(im.convert('RGB'))

_TF = None
def _init(tf):
    global _TF; _TF = tf
def _load(p):
    im = Image.open(p); im.draft('RGB', (448, 448))
    return _TF(im.convert('RGB')).numpy().astype(np.float16)

def run(paths, tf, fn, bs=128):
    # multiprocessing.Pool over pipes: /dev/shm is only 64 MB here, so no DataLoader workers
    import multiprocessing as mp
    outs, t0 = None, time.time()
    with mp.get_context('fork').Pool(22, initializer=_init, initargs=(tf,)) as pool:
        it = pool.imap(_load, paths, chunksize=16)
        for i in range(0, len(paths), bs):
            x = torch.from_numpy(np.stack([next(it) for _ in range(min(bs, len(paths) - i))]))
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                d = fn(x.cuda().float())
            d = {k: v.float().cpu().numpy().astype(np.float16) for k, v in d.items()}
            outs = {k: [] for k in d} if outs is None else outs
            for k in d: outs[k].append(d[k])
            if (i // bs) % 20 == 0: print(f'  {i}/{len(paths)}  {time.time()-t0:.0f}s', flush=True)
    return {k: np.concatenate(v) for k, v in outs.items()}

def tok_stats(tokens, prefix, n_prefix=1):
    # tokens: (B, N, D) with class token first
    cls, pt = tokens[:, 0], tokens[:, n_prefix:]
    return {f'{prefix}_cls': cls, f'{prefix}_mean': pt.mean(1), f'{prefix}_std': pt.float().std(1)}

def openclip_model(name, pretrained, layers):
    import open_clip
    m, _, pre = open_clip.create_model_and_transforms(name, pretrained=pretrained, device='cuda'); m.eval()
    vis = m.visual; grabbed = {}
    blocks = vis.trunk.blocks if hasattr(vis, 'trunk') else vis.transformer.resblocks
    batch_first = hasattr(vis, 'trunk') or getattr(vis.transformer, 'batch_first', True)
    npre = getattr(getattr(vis, 'trunk', None), 'num_prefix_tokens', 1) if hasattr(vis, 'trunk') else 1
    for L in layers:
        blocks[L - 1].register_forward_hook(lambda mod, i, o, L=L: grabbed.__setitem__(L, o if batch_first else o.transpose(0, 1)))
    def fn(x):
        grabbed.clear(); e = m.encode_image(x).float(); e = e / e.norm(dim=-1, keepdim=True)
        d = {'final': e}
        for L in layers:
            tk = grabbed[L]
            if npre == 0:  # SigLIP (no cls): use mean as "cls"
                d.update({f'L{L}_mean': tk.mean(1), f'L{L}_std': tk.float().std(1)})
            else:
                d.update(tok_stats(tk, f'L{L}', npre))
        return d
    return pre, fn

def dinov2_model():
    import timm
    m = timm.create_model('vit_base_patch14_dinov2.lvd142m', pretrained=True, img_size=224).cuda().eval()
    cfg = timm.data.resolve_data_config({}, model=m); cfg['input_size'] = (3, 224, 224); cfg['crop_pct'] = 1.0
    pre = timm.data.create_transform(**cfg); grabbed = {}
    for L in (6, 9):
        m.blocks[L - 1].register_forward_hook(lambda mod, i, o, L=L: grabbed.__setitem__(L, o))
    def fn(x):
        tk = m.forward_features(x); d = tok_stats(tk, 'L12', 1)
        for L in (6, 9): d.update(tok_stats(grabbed[L], f'L{L}', 1))
        return d
    return pre, fn

def vgg_model():
    import torchvision.models as tvm, torchvision.transforms as T
    m = tvm.vgg19(weights=tvm.VGG19_Weights.IMAGENET1K_V1).features.cuda().eval()
    idx = {'r11': 1, 'r21': 6, 'r31': 11, 'r41': 20, 'r51': 29}
    pre = T.Compose([T.Resize(256), T.CenterCrop(256), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def fn(x):
        d = {}
        for i, layer in enumerate(m):
            x = layer(x)
            for k, j in idx.items():
                if i == j: xf = x.float().flatten(2); d[f'{k}_mean'] = xf.mean(2); d[f'{k}_std'] = xf.std(2)
            if i == 29: break
        return d
    return pre, fn

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset'); ap.add_argument('--model'); ap.add_argument('--key')
    a = ap.parse_args()
    paths = Pool(a.dataset, TAGS[0]).paths()
    if a.model.startswith('openclip:'):
        _, n, p = a.model.split(':'); pre, fn = openclip_model(n, p, (3, 6, 9, 12))
    elif a.model == 'dinov2': pre, fn = dinov2_model()
    elif a.model == 'vgg': pre, fn = vgg_model()
    out = run(paths, pre, fn)
    np.savez(f'cache/feat_{a.dataset}_{a.key}.npz', **out)
    print('saved', {k: v.shape for k, v in out.items()})
