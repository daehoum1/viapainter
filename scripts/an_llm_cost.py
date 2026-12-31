"""Reviewer 2 (round 2): exact model IDs, access dates, tokens, API cost (list price reported by the API client) and
wall-clock of every LLM call that built a knowledge base, from the stored raw responses. -> results/an_llm_cost.csv"""
import json, glob, os, datetime as dt
import pandas as pd
G = {'WikiArt KB': ['assets/llm_raw/wikiart_d[012]_*.json', 'assets/llm_raw/dist_wikiart_*.json'],
     'MP100k KB': ['assets/llm_raw/mp100k_d[012]_*.json', 'assets/llm_raw/dist_mp100k_*.json'],
     'WD-Style KB': ['assets/wdstyle/raw/list_d[012]_*.json', 'assets/wdstyle/raw/dist_[0-9]*.json'],
     'SemArt school KB': ['assets/llm_raw/semart/school_*.json'], 'SemArt period KB': ['assets/llm_raw/semart/period_*.json'],
     'WikiArt KB (Haiku 4.5 draw)': ['assets/llm_raw/wikiart_h0_*.json'], 'MP100k KB (Haiku 4.5 draw)': ['assets/llm_raw/mp100k_h0_*.json'],
     'WikiArt KB (Opus 5.5 draw)': ['assets/llm_raw/wikiart_o0_*.json'], 'MP100k KB (Opus 5.5 draw)': ['assets/llm_raw/mp100k_o0_*.json']}
rows = []
for g, pats in G.items():
    fs = sorted({f for p in pats for f in glob.glob(p)}); ds = [json.load(open(f)) for f in fs]
    if not ds: print('missing', g); continue
    tok_in = sum(d['usage'].get('input_tokens', 0) + d['usage'].get('cache_read_input_tokens', 0) + d['usage'].get('cache_creation_input_tokens', 0) for d in ds)
    models = sorted({m for d in ds for m in d.get('modelUsage', {})})
    t = [os.path.getmtime(f) for f in fs]
    rows.append(dict(kb=g, calls=len(ds), models='+'.join(models), input_tokens=tok_in, output_tokens=sum(d['usage']['output_tokens'] for d in ds),
                     cost_usd=round(sum(d.get('total_cost_usd', 0) for d in ds), 2), api_minutes=round(sum(d['duration_ms'] for d in ds) / 6e4, 1),
                     errors=sum(bool(d.get('is_error')) for d in ds), first=dt.date.fromtimestamp(min(t)).isoformat(), last=dt.date.fromtimestamp(max(t)).isoformat()))
    print(rows[-1])
pd.DataFrame(rows).to_csv('results/an_llm_cost.csv', index=False)
