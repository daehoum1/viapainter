"""claude() / slug() helpers shared with gen_wdstyle_assets.py (copied verbatim)."""
import sys, os, json, re, subprocess, shutil, time, concurrent.futures as cf
sys.path.insert(0, 'scripts'); sys.path.insert(0, './external/llm_baselines'); sys.path.insert(0, './datasets/contrastive_concepts/src')
from encode_kb import norm
import gen_artist_kb as G, gen_artist_dist as D, gen_chils_kb as H
_UNUSED = ['High Renaissance', 'Impressionism', 'Dutch Golden Age', 'Romanticism', 'Mannerism', 'Baroque', 'Art Nouveau',
          'Rococo', 'Neoclassicism', 'Realism', 'Post-Impressionism']
EMPTY = G.EMPTY
def claude(system, prompt, rawf, pat=None, model='claude-sonnet-5'):
    """pat=None: plain-text answer (returned as text); otherwise the regex-extracted JSON is parsed and returned."""
    if not os.path.exists(rawf):
        for k in range(5):
            try:
                out = subprocess.run([shutil.which('claude') or '/usr/bin/claude', '-p', '--model', model, '--system-prompt', system, '--tools', '',
                                      '--no-session-persistence', '--output-format', 'json', prompt], cwd=EMPTY, capture_output=True, text=True, timeout=900)
                d = json.loads(out.stdout); assert not d.get('is_error') and d.get('result')
                if pat: json.loads(re.search(pat, d['result'], re.S).group(0))
                json.dump(d, open(rawf, 'w')); break
            except Exception as e: print('retry', rawf, repr(e)[:100], flush=True); time.sleep(20)
    t = json.load(open(rawf))['result']
    return json.loads(re.search(pat, t, re.S).group(0)) if pat else t
slug = lambda s: re.sub(r'[^A-Za-z0-9]+', '_', s)
