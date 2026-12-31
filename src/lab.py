"""Shared harness for style_new.

Loads the frozen-VLM pool (original val+test partitions) for one (dataset, backbone),
the artist of every pooled image, image paths, and the five ARTIST-DISJOINT
val/test resplits (seeds 42-46) that hyper2's CEF paper uses (analysis/r4_cache),
so every number here is directly comparable to CGPR / ZLaP / CEF under that protocol.
"""
from __future__ import annotations
import os, sys
import numpy as np

HYPER2 = "./external/hyper2_analysis"
R4 = os.path.join(HYPER2, "r4_cache")
SEEDS = (42, 43, 44, 45, 46)
DATASETS = ("wikiart", "mp100k")
TAGS = ("ViT-B-32_openai", "ViT-B-32_metaclip_fullcc",
        "EVA02-B-16_merged2b_s8b_b131k", "ViT-B-16-SigLIP_webli")
SHORT = dict(zip(TAGS, ("CLIP", "MetaCLIP", "EVA02", "SigLIP")))


def _hyper2():
    if HYPER2 not in sys.path:
        sys.path.insert(0, HYPER2)


class Pool:
    def __init__(self, dataset: str, tag: str):
        z = np.load(os.path.join(R4, f"{dataset}_{tag}.npz"), allow_pickle=True)
        self.dataset, self.tag = dataset, tag
        self.X = z["embs"].astype(np.float32)          # L2-normalised image embeddings
        self.Y = z["Y"].astype(np.float32)             # vanilla softmax scores
        self.T = z["clf"].astype(np.float32)           # class-name text classifier
        self.labels = z["labels"].astype(int)
        self.class_names = [str(c) for c in z["class_names"]]
        self.C = len(self.class_names)
        self.z = z
        self.splits = {s: (z[f"val_{s}"], z[f"test_{s}"]) for s in SEEDS}

    def artists(self):
        _hyper2()
        from artist_split import pool_artists
        a = pool_artists(self.dataset, self.class_names)
        assert len(a) == len(self.labels)
        return a

    def paths(self):
        _hyper2()
        from cgpr_lab import pool_paths
        p = pool_paths(self.dataset, self.class_names)
        assert len(p) == len(self.labels)
        return p


def metrics(y, pred, C):
    top1 = float((pred == y).mean())
    rec = [float((pred[y == c] == c).mean()) for c in range(C) if (y == c).any()]
    return {"top1": top1, "bacc": float(np.mean(rec))}
