"""Extra painter encodings for the review (same KB names): single template, bare name, and a style-free 'portrait' control
template. -> cache/textbank_extra/<ds>_<tag>.npz"""
import sys; sys.path.insert(0, 'src')
import numpy as np, torch, open_clip
import textbank
for ds in sys.argv[1].split(','):
    for tag in sys.argv[2].split(','):
        B = textbank.load(ds, tag); names = [str(n) for n in B['pnames']]
        mn, pt = textbank.MODELS[tag]; m, _, _ = open_clip.create_model_and_transforms(mn, pretrained=pt, device='cuda'); m.eval(); tok = open_clip.get_tokenizer(mn)
        def enc(texts):
            out = []
            with torch.no_grad():
                for i in range(0, len(texts), 256):
                    e = m.encode_text(tok(texts[i:i + 256]).cuda()).float(); out.append(e / e.norm(dim=-1, keepdim=True))
            return torch.cat(out).cpu().numpy()
        np.savez(f'cache/textbank_extra/{ds}_{tag}.npz', single=enc([f'a painting by {n}.' for n in names]), bare=enc(names),
                 photo=enc([f'a photo of {n}.' for n in names]))
        print(ds, tag, flush=True)
