"""Per-seed paired comparison vs CGPR / ZLaP / Vanilla on identical artist-disjoint splits: mean diff, pairs won, runs won."""
import sys, pandas as pd
sys.path.insert(0, 'scripts'); from summary import REF, BB
f = sys.argv[1]; metric = sys.argv[2] if len(sys.argv) > 2 else 'bacc'
d = pd.read_csv(f); d = d[d.selected_by == metric] if 'selected_by' in d else d
r = pd.read_csv(REF); r = r[r.metric == ('bAcc' if metric == 'bacc' else 'Top-1')]; r['backbone'] = r.backbone.map(BB)
c = pd.read_csv('./datasets/hyper2/results/supplementary/round5/per_seed.csv'); c = c[c.method == 'validation selected hybrid']
c = pd.DataFrame(dict(experiment='CEF(final)', dataset=c.dataset, backbone=c.backbone.map(BB), seed=c.seed, score=c['bAcc' if metric == 'bacc' else 'top1']))
r = pd.concat([r, c])
for ref in ('Vanilla', 'CGPR', 'ZLaP', 'CEF(final)'):
    x = r[r.experiment == ref][['dataset', 'backbone', 'seed', 'score']].merge(d[['dataset', 'backbone', 'seed', metric]], on=['dataset', 'backbone', 'seed'])
    x['diff'] = 100 * (x[metric] - x.score); pm = x.groupby(['dataset', 'backbone'])['diff'].mean()
    print(f'{metric} vs {ref:8s}: mean {x["diff"].mean():+.2f} pp, min pair {pm.min():+.2f}, pairs won {(pm > 0).sum()}/{len(pm)}, runs won {(x["diff"] > 0).sum()}/{len(x)}')
