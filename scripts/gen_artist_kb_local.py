"""Round-3 review (R2, optional): a KB from a non-Claude LLM. Same system prompt and user prompt as gen_artist_kb.py
(style names only), one draw with N=100 per style, generated locally with the open-weight Qwen2.5-7B-Instruct (Apache-2.0)
using its own generation defaults (the model's generation_config: temperature 0.7, top-p 0.8, top-k 20, repetition penalty
1.05), seed 0, up to 4 retries when the answer is not a JSON array.
usage: gen_artist_kb_local.py <ds> [draw=q0] -> assets/artist_kb_<ds>_<draw>.json (+ raw outputs in assets/llm_raw/)"""
import sys, json, re, os, time
sys.path.insert(0, 'src')
import torch
sys.modules["torchaudio"] = None   # the installed torchaudio build is broken and unused (same workaround as exp_mllm.py)
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from lab import Pool, TAGS
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
SYSTEM = 'You are an art historian. Answer with valid JSON only.'
PROMPT = ('List {n} painters whose works are most strongly associated with the art style "{style}". '
          'Include both famous and lesser-known painters who produced a substantial body of work in this style. '
          'Return a JSON array of full names only, most representative first.')
ds = sys.argv[1]; DRAW = sys.argv[2] if len(sys.argv) > 2 else 'q0'; N = 100
tok = AutoTokenizer.from_pretrained(MODEL); model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to('cuda').eval()
gcfg = model.generation_config.to_dict()
cls = Pool(ds, TAGS[0]).class_names; kb = {}; os.makedirs('assets/llm_raw', exist_ok=True)
for style in cls:
    rawf = f'assets/llm_raw/{ds}_{DRAW}_{style.replace(" ", "_").replace("/", "-")}.json'
    if os.path.exists(rawf):
        kb[style] = json.load(open(rawf))['names']; continue
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': PROMPT.format(n=N, style=style)}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to('cuda')
    for k in range(5):
        set_seed(k); t0 = time.time()
        with torch.no_grad(): out = model.generate(ids, max_new_tokens=3000, do_sample=True)
        txt = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        m = re.search(r'\[.*\]', txt, re.S)
        try:
            names = [str(n).strip() for n in json.loads(m.group(0)) if str(n).strip()]; break
        except Exception:
            print('retry', style, flush=True); names = None
    if names is None: raise RuntimeError(style)
    kb[style] = names
    json.dump(dict(model=MODEL, seed=k, generation_config=gcfg, text=txt, names=names, seconds=time.time() - t0,
                   output_tokens=int(out.shape[1] - ids.shape[1])), open(rawf, 'w'), ensure_ascii=False)
    print(ds, style, len(names), 'names', f'{time.time()-t0:.0f}s', flush=True)
json.dump({'model': MODEL, 'system': SYSTEM, 'prompt': PROMPT, 'n': N, 'draw': DRAW, 'generation_config': gcfg, 'kb': kb},
          open(f'assets/artist_kb_{ds}_{DRAW}.json', 'w'), indent=1, ensure_ascii=False)
