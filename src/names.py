"""Painter-name normalisation and KB <-> dataset matching (exact normalised name, or same first+last token)."""
import re, unicodedata, numpy as np
def norm(n):
    return re.sub(r'[^a-z ]', '', unicodedata.normalize('NFKD', str(n)).encode('ascii', 'ignore').decode().lower().replace('-', ' ')).strip()
def _fl(k):
    t = k.split(); return (t[0], t[-1]) if len(t) > 1 else (k, k)
def kb_hits(kb_names, artists):
    """bool mask over KB rows: painter matches any of `artists` (dataset artist strings)."""
    A = {norm(a) for a in artists}; FL = {_fl(a) for a in A if len(a.split()) > 1}
    return np.array([(norm(n) in A) or (_fl(norm(n)) in FL and len(norm(n).split()) > 1) for n in kb_names])
def image_in_kb(kb_names, artists):
    """bool mask over images: the image's painter matches some KB painter."""
    K = {norm(n) for n in kb_names}; FL = {_fl(k) for k in K if len(k.split()) > 1}
    return np.array([(norm(a) in K) or (len(norm(a).split()) > 1 and _fl(norm(a)) in FL) for a in artists])
