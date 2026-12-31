"""Replace every text bank's painter KB by its entity-level version (aliases merged by Wikidata QID).
Keeps the string-level KB as pE_raw / pM_raw / pnames_raw (+ fE_raw). Adds pkeys (entity keys), pvariants, pMc (membership
counts), pMd (LLM distributions; style datasets only), plabel. The map pM = 0.5*norm(pMc) + 0.5*pMd as before (style), or
the group mean of the stored map (SemArt). Extra template encodings (cache/textbank_extra) are merged the same way.
Writes results/entity_kb_stats.csv (KB size before/after, alias multiplicity, resolution rate)."""
import sys, glob, os; sys.path.insert(0, 'src')
import numpy as np, pandas as pd
import entities as EN
rows = []
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'cache/textbank/*.npz')):
    B = dict(np.load(f, allow_pickle=True)); base = os.path.basename(f)[:-4]; ds, tag = base.split('_', 1)
    names = [str(n) for n in (B.get('pnames_raw', B['pnames']))]; E = B.get('pE_raw', B['pE']); M = B.get('pM_raw', B['pM']); FE = B.get('fE_raw', B['fE'])
    if ds in ('wikiart', 'mp100k', 'wdstyle'):
        if ds == 'wdstyle': mc = np.load(f'cache/kb_wdstyle_U_{tag}.npz', allow_pickle=True); md = np.load(f'cache/kbdist_wdstyle_U_{tag}.npz', allow_pickle=True)
        else: mc = np.load(f'cache/kb_{ds}_d0+d1+d2_ViT-B-32_openai.npz', allow_pickle=True); md = np.load(f'cache/kbdist_{ds}_U_ViT-B-32_openai.npz', allow_pickle=True)
        assert [str(n) for n in mc['names']] == names and [str(n) for n in md['names']] == names
        Mc, Md = mc['M'].astype(float), md['M'].astype(float)
    else:
        Mc, Md = M.astype(float), None
    c = EN.canon(names, E, Mc, Md)
    if Md is not None:
        Mde = c['Md'] / c['Md'].sum(1, keepdims=True); pM = 0.5 * c['Mc'] / c['Mc'].sum(1, keepdims=True) + 0.5 * Mde
    else:
        pM = c['Mc'] / c['Mc'].sum(1, keepdims=True)
    fE = np.stack([FE[g].mean(0) for g in c['groups']]); fE /= np.linalg.norm(fE, axis=1, keepdims=True)
    B.update(pE_raw=E, pM_raw=M, pnames_raw=np.array(names), fE_raw=FE, pE=c['E'], pM=pM.astype(np.float32), pnames=c['label'], pkeys=c['keys'],
             pvariants=c['variants'], pMc=c['Mc'], fE=fE.astype(np.float32))
    if c['Md'] is not None: B['pMd'] = c['Md']
    np.savez(f, **B)
    xf = f'cache/textbank_extra/{ds}_{tag}.npz'
    if os.path.exists(xf):
        X = dict(np.load(xf)); X = {k: v for k, v in X.items() if not k.endswith('_ent')}
        for k in list(X):
            m = np.stack([X[k][g].mean(0) for g in c['groups']]); X[k + '_ent'] = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
        np.savez(xf, **X)
    mult = np.array([len(g) for g in c['groups']])
    rows.append(dict(bank=base, n_names=len(names), n_entities=len(mult), n_resolved_entities=int(sum(not k.startswith('s:') for k in c['keys'])),
                     n_merged_entities=int((mult > 1).sum()), max_aliases=int(mult.max()), names_in_merged=int(mult[mult > 1].sum())))
    print(rows[-1], flush=True)
old = pd.read_csv('results/entity_kb_stats.csv') if os.path.exists('results/entity_kb_stats.csv') else pd.DataFrame(columns=['bank'])
new = pd.DataFrame(rows); pd.concat([old[~old.bank.isin(new.bank)], new]).sort_values('bank').to_csv('results/entity_kb_stats.csv', index=False)
