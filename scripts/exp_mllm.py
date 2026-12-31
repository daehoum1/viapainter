"""M3: open multimodal-LLM baseline (Qwen2.5-VL-7B-Instruct), zero-shot multiple choice over the style names.
Run once over the pooled images (and optionally the held-out split); per-seed test metrics are computed on the same
artist-disjoint test partitions as every other method. Greedy decoding; answers are matched to the class list
(exact, then case-insensitive containment); unmatched answers count as errors.
usage: exp_mllm.py <ds> [--heldout] -> results/exp_mllm/<ds>_<split>.npz (raw answers + predictions)"""
import sys, os, re, time, argparse; sys.path.insert(0, 'src'); sys.path.insert(0, './external/ugsp')
import numpy as np, torch
from PIL import Image
import data
from lab import Pool, TAGS
from ugsp.clip_encoder import STYLE_DISPLAY_NAMES
ap = argparse.ArgumentParser(); ap.add_argument('ds'); ap.add_argument('--heldout', action='store_true'); ap.add_argument('--bs', type=int, default=32)
a = ap.parse_args(); os.makedirs('results/exp_mllm', exist_ok=True)
sys.modules['torchaudio'] = None  # broken in this environment; not needed for image-text models
from transformers import AutoProcessor, AutoModelForImageTextToText
MID = 'Qwen/Qwen2.5-VL-7B-Instruct'
proc = AutoProcessor.from_pretrained(MID, min_pixels=128 * 28 * 28, max_pixels=448 * 448); proc.tokenizer.padding_side = 'left'
model = AutoModelForImageTextToText.from_pretrained(MID, torch_dtype=torch.bfloat16).to('cuda').eval()
if a.ds == 'wdstyle':
    import pandas as pd, textbank
    _d = pd.read_csv('data_wdstyle/meta.csv'); cn = disp = textbank.WD_STYLES
    paths = list(_d.path); labels = _d['style'].map({c: i for i, c in enumerate(cn)}).values
else:
    P = Pool(a.ds, TAGS[0]); cn = P.class_names; disp = [STYLE_DISPLAY_NAMES.get(c, c) if a.ds == 'wikiart' else c for c in cn]
if a.ds == 'wdstyle': pass
elif a.heldout:
    _, _, labels, _, fn = data.heldout(a.ds, TAGS[0]); paths = [f'{data.IMG_ROOT[a.ds]}/{f}' for f in fn]
else:
    paths = P.paths(); labels = P.labels
question = ('Which art style does this painting belong to? Choose exactly one option from this list: '
            + '; '.join(disp) + '. Answer with the style name only.')
def parse(ans):
    s = ans.strip().strip('.').lower()
    for i, d in enumerate(disp):
        if s == d.lower(): return i
    hits = [i for i, d in enumerate(disp) if d.lower() in s]
    if hits: return max(hits, key=lambda i: len(disp[i]))  # longest match ('Post-Impressionism' over 'Impressionism')
    return -1
answers, preds, t0 = [], [], time.time()
for i in range(0, len(paths), a.bs):
    ims = []
    for p in paths[i:i + a.bs]:
        im = Image.open(p); im.draft('RGB', (896, 896)); im = im.convert('RGB'); im.thumbnail((448, 448)); ims.append(im)
    msgs = [[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': question}]}] for _ in ims]
    texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
    inp = proc(text=texts, images=ims, return_tensors='pt', padding=True).to('cuda')
    with torch.no_grad(): out = model.generate(**inp, max_new_tokens=16, do_sample=False)
    dec = proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
    answers += dec; preds += [parse(d) for d in dec]
    if (i // a.bs) % 50 == 0: print(f'{i}/{len(paths)} {time.time()-t0:.0f}s', dec[:2], flush=True)
preds = np.array(preds); np.savez(f'results/exp_mllm/{a.ds}_{"heldout" if a.heldout else "pool"}.npz', preds=preds, answers=np.array(answers, dtype=object), labels=labels)
print('unparsed %.2f%%' % (100 * (preds < 0).mean()), 'acc %.2f' % (100 * (preds == labels).mean()))
