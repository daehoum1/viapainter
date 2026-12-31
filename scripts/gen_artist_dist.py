"""Second LLM pass: for every painter in the KB union, the LLM's estimate of how that painter's
output splits across the dataset's STYLE NAMES (+ 'other'). Uses painter names + style names only."""
import sys, json, re, os, subprocess, shutil, time, concurrent.futures as cf
sys.path.insert(0, 'src'); sys.path.insert(0, 'scripts')
from lab import Pool, TAGS
from encode_kb import norm
EMPTY = '/tmp/claude-0/-workspace/90af7913-77b5-4138-a96b-9a2c35e346c8/scratchpad/empty'
SYSTEM = 'You are an art historian. Answer with valid JSON only.'
PROMPT = ('Style list: {styles}.\nFor each painter below, estimate what fraction of their surviving paintings belongs to each style in the list. '
          'Use the key "other" for work outside the list. Fractions for a painter must sum to 1; omit zero entries. '
          'If you do not know a painter, give {{"other": 1}}.\nReturn one JSON object mapping each painter name exactly as written to its fraction object.\n'
          'Painters:\n{names}')
B = 40
def call(args, tries=4):
    ds, bi, names, styles = args
    rawf = f'assets/llm_raw/dist_{ds}_{bi:03d}.json'
    if os.path.exists(rawf): d = json.load(open(rawf))
    else:
        for k in range(tries):
            try:
                out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', 'claude-sonnet-5', '--system-prompt', SYSTEM,
                                      '--tools', '', '--no-session-persistence', '--output-format', 'json',
                                      PROMPT.format(styles='; '.join(styles), names='\n'.join(names))], cwd=EMPTY, capture_output=True, text=True, timeout=900)
                d = json.loads(out.stdout); json.loads(re.search(r'\{.*\}', d['result'], re.S).group(0)); break
            except Exception as e: print('retry', bi, repr(e)[:150], flush=True); time.sleep(20)
        json.dump(d, open(rawf, 'w'))
    return bi, json.loads(re.search(r'\{.*\}', d['result'], re.S).group(0))
if __name__ == '__main__':
    ds, draws = sys.argv[1], sys.argv[2].split(',')
    styles = Pool(ds, TAGS[0]).class_names; seen = {}
    for d in draws:
        kb = json.load(open(f'assets/artist_kb_{ds}_{d}.json'))['kb']
        for s in styles:
            for n in kb[s]: seen.setdefault(norm(n), n)
    names = sorted(seen.values()); batches = [(ds, i // B, names[i:i + B], styles) for i in range(0, len(names), B)]
    print(ds, len(names), 'painters', len(batches), 'calls', flush=True); res = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for bi, r in ex.map(call, batches): res.update(r); print(' batch', bi, len(r), flush=True)
    json.dump({'model': 'claude-sonnet-5', 'system': SYSTEM, 'prompt': PROMPT, 'draws': draws, 'styles': styles, 'dist': res},
              open(f'assets/artist_dist_{ds}_{"+".join(draws)}.json', 'w'), indent=1, ensure_ascii=False)
