"""Revision 1 (R1-2): larger open-weight multimodal LLMs asked directly for the style. Same question, option list, image size
(longest side 448), greedy decoding and answer matching as exp_mllm.py (Qwen2.5-VL-7B); only the runtime is vLLM.
usage: exp_mllm_vllm.py <hf model id> <short name> [--sets a,b] [--side 448[,896]] [--limit N] -> results/exp_mllm/<short>/<set>.npz"""
import sys, os, json, time, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from vllm import LLM, SamplingParams
SETS = 'wikiart_pool,mp100k_pool,wdstyle_pool,wikiart_heldout,mp100k_heldout'
def parse(ans, disp):
    s = ans.strip().strip('.').lower()
    for i, d in enumerate(disp):
        if s == d.lower(): return i
    hits = [i for i, d in enumerate(disp) if d.lower() in s]
    return max(hits, key=lambda i: len(disp[i])) if hits else -1
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mid'); ap.add_argument('short'); ap.add_argument('--sets', default=SETS); ap.add_argument('--side', default='448')
    ap.add_argument('--limit', type=int, default=0); ap.add_argument('--mem', type=float, default=0.9); ap.add_argument('--maxlen', type=int, default=4096)
    ap.add_argument('--tiles', default='', help='InternVL: maximal number of 448-pixel tiles per image; a comma-separated list runs each value'); a = ap.parse_args()
    TILES = [int(x) for x in a.tiles.split(',')] if a.tiles else [None]
    M = json.load(open('results/exp_mllm/manifest.json')); out = f'results/exp_mllm/{a.short}'; os.makedirs(out, exist_ok=True)
    llm = LLM(a.mid, dtype='bfloat16', gpu_memory_utilization=a.mem, max_model_len=a.maxlen, limit_mm_per_prompt={'image': 1}, max_num_seqs=128, seed=0)
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.mid); sp = SamplingParams(temperature=0.0, max_tokens=16)
    for side, tl, name in [(int(x), t, n) for x in a.side.split(',') for t in TILES for n in a.sets.split(',')]:
        def load(p, side=side):
            im = Image.open(p); im.draft('RGB', (2 * side, 2 * side)); im = im.convert('RGB'); im.thumbnail((side, side)); return im
        f = f'{out}/{name}{"" if side == 448 else f"_side{side}"}{f"_tiles{tl}" if len(TILES) > 1 else ""}{f"_n{a.limit}" if a.limit else ""}.npz'
        if os.path.exists(f): print('exists', f); continue
        D = M[name]; idx = np.arange(len(D['paths'])); y = np.array(D['labels'])
        if a.limit: idx = np.sort(np.random.default_rng(0).permutation(len(idx))[:a.limit])
        q = 'Which art style does this painting belong to? Choose exactly one option from this list: ' + '; '.join(D['disp']) + '. Answer with the style name only.'
        kw = {} if tl is None else {'mm_processor_kwargs': {'crop_to_patches': tl > 1, 'max_patches': tl}}
        prompt = proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': q}]}], tokenize=False, add_generation_prompt=True)
        ans, t0 = [], time.time()
        with ThreadPoolExecutor(12) as ex:
            for j in range(0, len(idx), 1024):
                ims = list(ex.map(load, [D['paths'][i] for i in idx[j:j + 1024]]))
                ans += [o.outputs[0].text for o in llm.generate([{'prompt': prompt, 'multi_modal_data': {'image': im}, **kw} for im in ims], sp, use_tqdm=False)]
                print(name, len(ans), '/', len(idx), f'{time.time()-t0:.0f}s', ans[-2:], flush=True)
        p = np.array([parse(s, D['disp']) for s in ans]); yy = y[idx]
        np.savez(f, preds=p, answers=np.array(ans, dtype=object), labels=yy, idx=idx)
        print(f'{a.short} {name} side {side} tiles {tl} n={len(idx)} {time.time()-t0:.0f}s: unparsed {100*(p<0).mean():.2f}% top1 {100*(p==yy).mean():.2f} bAcc {100*np.mean([(p[yy==c]==c).mean() for c in np.unique(yy)]):.2f}', flush=True)
if __name__ == '__main__': main()
