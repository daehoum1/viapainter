"""Motivating analysis (no transduction, no tuning): for images whose painter is in the KB,
(i) painter identification accuracy of the frozen VLM among ALL KB painters (top-1 / top-5),
(ii) style accuracy of the class-name zero-shot classifier, and
(iii) style accuracy of 'the LLM style of the top-1 recognised painter' (argmax of that painter's map row).
Also (iv) for images whose painter is NOT in the KB, the style accuracy of (iii) -- association without identity.
-> results/an_recognition.csv (pool = pooled val+test, all images; heldout WikiArt too)"""
import sys, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd, torch
from lab import TAGS, SHORT
import data, textbank, names, entities
rows = []
for ds in ('wikiart', 'mp100k'):
    for tag in list(TAGS) + ['ViT-L-14_openai', 'SO400M-SigLIP-384']:
        B = textbank.load(ds, tag); kbn = B['pnames']; M = B['pM'] / B['pM'].sum(1, keepdims=True)
        for split in ('pool', 'heldout'):
            if split == 'heldout' and ds == 'mp100k': continue
            try:
                if split == 'pool': X, Y, y, _, A = data.pool(ds, tag)
                else: X, Y, y, A, _ = data.heldout(ds, tag)
            except FileNotFoundError: continue
            X = torch.tensor(X, device='cuda'); E = torch.tensor(B['pE'], device='cuda')
            top5 = torch.cat([(X[i:i + 8192] @ E.T).topk(5, dim=1).indices for i in range(0, len(X), 8192)]).cpu().numpy()
            kbk = B['pkeys']; an = np.array([entities.key(a) for a in A])
            inkb = entities.image_entity_in_kb(B['pkeys'], B['pvariants'], A)
            # identity hit: predicted KB painter's normalised name equals (or first/last matches) the image's painter
            def same(k, a):
                return k == a
            hit1 = np.array([same(kbk[top5[i, 0]], an[i]) for i in range(len(an))])
            hit5 = np.array([any(same(kbk[j], an[i]) for j in top5[i]) for i in range(len(an))])
            via = M[top5[:, 0]].argmax(1); van = Y.argmax(1)
            Mt = torch.tensor(M, device='cuda', dtype=torch.float32)
            soft = torch.cat([torch.softmax((X[i:i + 8192] @ E.T) / 0.01, 1) @ Mt for i in range(0, len(X), 8192)]).argmax(1).cpu().numpy()
            def bacc(mask, pred):
                return float(np.mean([(pred[mask & (y == c)] == c).mean() for c in range(Y.shape[1]) if (mask & (y == c)).any()]))
            rows.append(dict(dataset=ds, backbone=SHORT.get(tag, tag), split=split, n=len(y), frac_inKB=inkb.mean(),
                             painter_top1_inKB=hit1[inkb].mean(), painter_top5_inKB=hit5[inkb].mean(), n_kb=len(kbn),
                             style_vanilla_bacc_inKB=bacc(inkb, van), style_via_painter_bacc_inKB=bacc(inkb, via),
                             style_vanilla_bacc_outKB=bacc(~inkb, van), style_via_painter_bacc_outKB=bacc(~inkb, via),
                             style_vanilla_bacc_all=bacc(np.ones_like(inkb), van), style_via_painter_bacc_all=bacc(np.ones_like(inkb), via),
                             style_soft_painters_bacc_all=bacc(np.ones_like(inkb), soft), style_soft_painters_bacc_inKB=bacc(inkb, soft), style_soft_painters_bacc_outKB=bacc(~inkb, soft)))
            print({k: (round(100 * v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
_sfx = '_lex' if os.environ.get('ENTITY_LEXICAL') == '1' else ''
pd.DataFrame(rows).to_csv(f'results/an_recognition{_sfx}.csv', index=False)
