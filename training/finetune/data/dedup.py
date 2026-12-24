"""Duplicate বাদ: হুবহু এক (hash) আর প্রায়-একই (MinHash)। বাংলাসহ সব লিপিতে কাজ করে।"""

from __future__ import annotations

import hashlib
import unicodedata

import numpy as np

from datasketch import MinHash, MinHashLSH

_SHINGLE = 5


def tokens(text: str) -> list[str]:
    """শব্দে ভাগ করা। অক্ষর, সংখ্যা আর যুক্ত চিহ্ন (যেমন বাংলা কার: া ু ি) শব্দের অংশ।

    শুধু \\w ব্যবহার করলে বাংলা কার-চিহ্নে শব্দ ভেঙে যায় ("লুপ" → "ল", "প")।
    """
    chars = [c if c == "_" or unicodedata.category(c)[0] in "LNM" else " " for c in text.lower()]
    return "".join(chars).split()


def exact_key(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


class Deduper:
    def __init__(self, threshold: float, num_perm: int):
        self._num_perm = num_perm
        self._exact: set[str] = set()
        self._threshold = threshold
        # duplicate মিস না করাকে বেশি গুরুত্ব; ভুল candidate নিচে আসল মিল মেপে বাদ পড়ে
        self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm, weights=(0.1, 0.9))
        self._hashes: list[np.ndarray] = []  # শুধু hash মান রাখা, পুরো MinHash না (মেমরি বাঁচাতে)

    def _minhash(self, text: str) -> MinHash:
        toks = tokens(text)
        grams = [" ".join(toks[i:i + _SHINGLE]) for i in range(len(toks) - _SHINGLE + 1)] or toks
        mh = MinHash(num_perm=self._num_perm)
        mh.update_batch([g.encode("utf-8") for g in grams])
        return mh

    def seen(self, text: str) -> bool:
        """আগে একই বা প্রায়-একই লেখা দেখা হয়ে থাকলে True; না হলে মনে রেখে False।"""
        key = exact_key(text)
        if key in self._exact:
            return True
        mh = self._minhash(text)
        for cand in self._lsh.query(mh):
            if float(np.mean(mh.hashvalues == self._hashes[int(cand)])) >= self._threshold:
                return True
        self._exact.add(key)
        self._lsh.insert(str(len(self._hashes)), mh)
        self._hashes.append(mh.hashvalues.copy())
        return False
