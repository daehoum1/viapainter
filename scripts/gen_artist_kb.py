"""Build the LLM artist->style knowledge base from STYLE NAMES ONLY (no dataset metadata).
One independent headless Claude Sonnet 5 call per style; raw responses kept in assets/llm_raw/."""
import sys, json, re, subprocess, os, shutil, concurrent.futures as cf
sys.path.insert(0, 'src')
from lab import Pool, TAGS
EMPTY = '/tmp/claude-0/-workspace/90af7913-77b5-4138-a96b-9a2c35e346c8/scratchpad/empty'
SYSTEM = 'You are an art historian. Answer with valid JSON only.'
PROMPT = ('List {n} painters whose works are most strongly associated with the art style "{style}". '
          'Include both famous and lesser-known painters who produced a substantial body of work in this style. '
          'Return a JSON array of full names only, most representative first.')
N = int(os.environ.get('N_ART', 100)); MODEL = os.environ.get('KB_MODEL', 'claude-sonnet-5'); DRAW = os.environ.get('DRAW', 'd0')

def call(style, tries=4):
    import time, shutil
    rawf = f'assets/llm_raw/{DS}_{DRAW}_{style.replace(" ", "_").replace("/", "-")}.json'
    if os.path.exists(rawf):
        d = json.load(open(rawf)); return style, json.loads(re.search(r'\[.*\]', d['result'], re.S).group(0)), d
    for k in range(tries):
        try: return _call(style)
        except Exception as e:
            print('retry', style, repr(e)[:200], flush=True); time.sleep(20)
    raise RuntimeError(style)

def _call(style):
    out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', MODEL, '--system-prompt', SYSTEM, '--tools', '',
                          '--no-session-persistence', '--output-format', 'json', PROMPT.format(n=N, style=style)],
                         cwd=EMPTY, capture_output=True, text=True, timeout=900)
    d = json.loads(out.stdout); txt = d['result']
    names = json.loads(re.search(r'\[.*\]', txt, re.S).group(0))
    return style, names, d

DS = None
if __name__ == "__main__":
    for ds in sys.argv[1:]:
        DS = ds; globals()["DS"] = ds
        styles = Pool(ds, TAGS[0]).class_names; kb = {}
        with cf.ThreadPoolExecutor(8) as ex:
            for style, names, raw in ex.map(call, styles):
                kb[style] = names
                json.dump(raw, open(f'assets/llm_raw/{ds}_{DRAW}_{style.replace(" ", "_").replace("/", "-")}.json', 'w'))
                print(ds, style, len(names), flush=True)
        json.dump({'model': MODEL, 'system': SYSTEM, 'prompt': PROMPT, 'n': N, 'draw': DRAW, 'kb': kb},
                  open(f'assets/artist_kb_{ds}_{DRAW}.json', 'w'), indent=1, ensure_ascii=False)
