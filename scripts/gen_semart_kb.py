"""LLM painter KB for the SemArt tasks, from CLASS NAMES ONLY (same recipe as the style KB: 3 list draws + a distribution pass).
task school: 'painters of the X school'; task period: 'painters who produced most of their work between A and B'."""
import sys, json, re, os, subprocess, shutil, time, concurrent.futures as cf
sys.path.insert(0, 'scripts')
EMPTY = '/tmp/claude-0/-workspace/90af7913-77b5-4138-a96b-9a2c35e346c8/scratchpad/empty'
SYSTEM = 'You are an art historian. Answer with valid JSON only.'
LIST = {'school': ('List {n} painters who belong to the {c} school of painting. Include both famous and lesser-known painters '
                   'who produced a substantial body of work. Return a JSON array of full names only, most representative first.'),
        'period': ('List {n} painters who produced most of their paintings between {a} and {b}. Include both famous and lesser-known '
                   'painters who produced a substantial body of work. Return a JSON array of full names only, most representative first.')}
DIST = {'school': ('School list: {cls}.\nFor each painter below, estimate the probability that the painter is assigned to each school in the list '
                   '(by nationality or training). Use the key "other" for schools outside the list. Probabilities for a painter must sum to 1; omit zero entries. '
                   'If you do not know a painter, give {{"other": 1}}.\nReturn one JSON object mapping each painter name exactly as written to its probability object.\nPainters:\n{names}'),
        'period': ('Period list: {cls}.\nFor each painter below, estimate what fraction of their surviving paintings was made in each period of the list. '
                   'Use the key "other" for work outside the list. Fractions for a painter must sum to 1; omit zero entries. '
                   'If you do not know a painter, give {{"other": 1}}.\nReturn one JSON object mapping each painter name exactly as written to its fraction object.\nPainters:\n{names}')}
def claude(prompt, rawf, pat, tries=4):
    if os.path.exists(rawf): d = json.load(open(rawf))
    else:
        for k in range(tries):
            try:
                out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', 'claude-sonnet-5', '--system-prompt', SYSTEM, '--tools', '',
                                      '--no-session-persistence', '--output-format', 'json', prompt], cwd=EMPTY, capture_output=True, text=True, timeout=900)
                d = json.loads(out.stdout); json.loads(re.search(pat, d['result'], re.S).group(0)); json.dump(d, open(rawf, 'w')); break
            except Exception as e: print('retry', rawf, repr(e)[:120], flush=True); time.sleep(20)
    return json.loads(re.search(pat, d['result'], re.S).group(0))
if __name__ == '__main__':
    from encode_kb import norm
    task = sys.argv[1]; classes = json.load(open('data_semart/classes.json'))[task]; os.makedirs('assets/llm_raw/semart', exist_ok=True)
    def lst(args):
        c, dr = args
        p = LIST[task].format(n=100, c=c, a=c.split('-')[0], b=c.split('-')[-1])
        return c, dr, claude(p, f'assets/llm_raw/semart/{task}_{dr}_{c}.json', r'\[.*\]')
    kb = {dr: {} for dr in ('d0', 'd1', 'd2')}
    with cf.ThreadPoolExecutor(8) as ex:
        for c, dr, names in ex.map(lst, [(c, dr) for dr in kb for c in classes]): kb[dr][c] = names
    seen = {}
    for dr in kb:
        for c in classes:
            for n in kb[dr][c]: seen.setdefault(norm(n), n)
    painters = sorted(seen.values()); batches = [painters[i:i + 40] for i in range(0, len(painters), 40)]
    def dist(args):
        i, b = args; return claude(DIST[task].format(cls='; '.join(classes), names='\n'.join(b)), f'assets/llm_raw/semart/{task}_dist_{i:03d}.json', r'\{.*\}')
    D = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(dist, enumerate(batches)): D.update(r)
    json.dump({'model': 'claude-sonnet-5', 'system': SYSTEM, 'list_prompt': LIST[task], 'dist_prompt': DIST[task], 'classes': classes, 'kb': kb, 'dist': D},
              open(f'assets/semart_kb_{task}.json', 'w'), indent=1, ensure_ascii=False)
    print(task, len(painters), 'painters', len(D), 'distributions', flush=True)
