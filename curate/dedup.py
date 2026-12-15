"""Duplicates and contamination, on normalized problem text (common.norm_text).

- exact duplicates: same normalized text;
- near duplicates: MinHash over word shingles with LSH banding; two problems whose signatures agree on
  >= near_threshold of positions (an estimate of their shingle Jaccard similarity) are duplicates.
  The many sources overlap (Big-Math contains MATH, Omni-MATH and olympiad problems that DeepScaleR,
  NuminaMath and OpenR1 also carry), usually reworded slightly;
- contamination: a problem sharing any `ngram`-word sequence with an evaluation problem, or a near duplicate
  of one, is dropped.
Hashes are fixed functions, not Python's hash(), so results are the same in every run. The contamination n-grams
use 64-bit hashes (blake2b): with crc32's 32 bits, a few million evaluation n-grams made ~0.06% of all other
n-grams match by chance, so a long problem (a question with ten options: ~100 n-grams) was flagged ~6% of the time.
"""
from __future__ import annotations

import hashlib
import zlib
from collections import defaultdict

import numpy as np

from .common import norm_text

_P = np.uint64(4294967291)   # largest prime below 2^32: (a*x + b) stays below 2^64 for 32-bit a, x, b


class MinHasher:
    def __init__(self, num_perm: int = 64, shingle_words: int = 5, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, 2**32 - 5, num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 2**32 - 5, num_perm, dtype=np.uint64)
        self.k = shingle_words

    def shingles(self, norm: str) -> np.ndarray:
        w = norm.split()
        grams = [" ".join(w[i:i + self.k]) for i in range(max(len(w) - self.k + 1, 1))] if w else [""]
        return np.fromiter((zlib.crc32(g.encode()) for g in set(grams)), dtype=np.uint64)

    def signature(self, norm: str) -> np.ndarray:
        x = self.shingles(norm)[:, None]
        return ((self.a[None, :] * x + self.b[None, :]) % _P).min(axis=0).astype(np.uint32)


def _band_keys(sig: np.ndarray, bands: int):
    rows = len(sig) // bands
    return [(i, sig[i * rows:(i + 1) * rows].tobytes()) for i in range(bands)]


def dedup(cands: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    """Keep the first of each group of duplicates (candidates come in config source order, so earlier
    sources win). Returns kept candidates and counts {exact, near} of dropped ones per source.
    Adds "_norm" and "_sig" to each kept candidate (used by decontamination)."""
    d = cfg["dedup"]
    dropped = defaultdict(lambda: {"exact": 0, "near": 0})
    seen, first = set(), []
    for c in cands:
        # code candidates compare the statement without a dataset's wrapper, starter code or markup
        c["_norm"] = c.get("_dedup_text") or norm_text(c["problem"])
        if c["_norm"] in seen:
            dropped[c["source"]]["exact"] += 1
            continue
        seen.add(c["_norm"])
        first.append(c)
    mh = MinHasher(d["num_perm"], d["shingle_words"])
    buckets = defaultdict(list)
    kept = []
    for c in first:
        sig = mh.signature(c["_norm"])
        c["_sig"] = sig
        dup = False
        keys = _band_keys(sig, d["bands"])
        for key in keys:
            for j in buckets.get(key, ())[:20]:   # compare with the first few in the bucket: linear time
                if (kept[j]["_sig"] == sig).mean() >= d["near_threshold"]:
                    dup = True
                    break
            if dup:
                break
        if dup:
            dropped[c["source"]]["near"] += 1
            continue
        for key in keys:
            buckets[key].append(len(kept))
        kept.append(c)
    return kept, dict(dropped)


def _h64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


class Decontaminator:
    def __init__(self, eval_problems: list[str], cfg: dict):
        d, dd = cfg["decontaminate"], cfg["dedup"]
        self.n = d["ngram"]
        self.threshold = d["near_threshold"]
        self.bands = dd["bands"]
        self.mh = MinHasher(dd["num_perm"], dd["shingle_words"])
        self.grams, self.exact, self.buckets, self.sigs = set(), set(), defaultdict(list), []
        for p in eval_problems:
            norm = norm_text(p)
            self.exact.add(norm)
            self.grams |= self._grams(norm)
            sig = self.mh.signature(norm)
            for key in _band_keys(sig, self.bands):
                self.buckets[key].append(len(self.sigs))
            self.sigs.append(sig)

    def _grams(self, norm: str) -> set[int]:
        w = norm.split()
        return {_h64(" ".join(w[i:i + self.n])) for i in range(len(w) - self.n + 1)}

    def reason(self, norm: str, sig: np.ndarray | None = None) -> str | None:
        """Why a problem counts as contaminated (exact, ngram, near), or None."""
        if norm in self.exact:
            return "exact"
        if self.grams and not self._grams(norm).isdisjoint(self.grams):
            return "ngram"
        sig = self.mh.signature(norm) if sig is None else sig
        for key in _band_keys(sig, self.bands):
            for j in self.buckets.get(key, ()):
                if (self.sigs[j] == sig).mean() >= self.threshold:
                    return "near"
        return None
