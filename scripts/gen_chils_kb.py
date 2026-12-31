"""CHiLS-style comparison KB: LLM-generated SUBCATEGORIES of each style (no painters), style names only."""
import sys, json, re, os, subprocess, shutil, time, concurrent.futures as cf
sys.path.insert(0, 'src')
from lab import Pool, TAGS
EMPTY = '/tmp/claude-0/-workspace/90af7913-77b5-4138-a96b-9a2c35e346c8/scratchpad/empty'
SYSTEM = 'You are an art historian. Answer with valid JSON only.'
PROMPT = ('List {n} distinct subcategories of "{style}" painting: sub-movements, regional schools, phases, typical genres '
          'and characteristic kinds of works. Do not name any individual artist. Return a JSON array of short noun phrases.')
def call(a, tries=4):
    ds, style = a; rawf = f'assets/llm_raw/chils_{ds}_{style.replace(" ", "_").replace("/", "-")}.json'
    if not os.path.exists(rawf):
        for k in range(tries):
            try:
                out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', 'claude-sonnet-5', '--system-prompt', SYSTEM, '--tools', '',
                                      '--no-session-persistence', '--output-format', 'json', PROMPT.format(n=40, style=style)], cwd=EMPTY, capture_output=True, text=True, timeout=900)
                d = json.loads(out.stdout); json.loads(re.search(r'\[.*\]', d['result'], re.S).group(0)); json.dump(d, open(rawf, 'w')); break
            except Exception as e: print('retry', style, repr(e)[:120], flush=True); time.sleep(20)
    d = json.load(open(rawf)); return style, json.loads(re.search(r'\[.*\]', d['result'], re.S).group(0))
for ds in sys.argv[1:]:
    styles = Pool(ds, TAGS[0]).class_names
    with cf.ThreadPoolExecutor(8) as ex: kb = dict(ex.map(call, [(ds, s) for s in styles]))
    json.dump({'model': 'claude-sonnet-5', 'system': SYSTEM, 'prompt': PROMPT, 'n': 40, 'kb': kb}, open(f'assets/chils_kb_{ds}.json', 'w'), indent=1, ensure_ascii=False)
    print(ds, {s: len(v) for s, v in kb.items()}, flush=True)
