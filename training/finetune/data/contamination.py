"""মূল্যায়নের প্রশ্ন ট্রেনিং ডেটায় ঢুকলে score মিথ্যা বড় দেখায়। এখানে n-gram মিলিয়ে সেগুলো ধরা হয়।"""

from __future__ import annotations

from typing import Iterable

from finetune.data.dedup import tokens


def _grams(toks: list[str], n: int) -> Iterable[tuple[str, ...]]:
    return (tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


class ContaminationIndex:
    def __init__(self, eval_texts: Iterable[str], n: int):
        self._n = n
        self._grams: set[tuple[str, ...]] = set()
        self._short: set[tuple[str, ...]] = set()  # n-এর চেয়ে ছোট eval লেখা, পুরোটা একসাথে
        for text in eval_texts:
            toks = tokens(text)
            if len(toks) >= n:
                self._grams.update(_grams(toks, n))
            elif toks:
                self._short.add(tuple(toks))

    def is_contaminated(self, text: str) -> bool:
        toks = tokens(text)
        if any(g in self._grams for g in _grams(toks, self._n)):
            return True
        for short in self._short:
            k = len(short)
            if any(tuple(toks[i:i + k]) == short for i in range(len(toks) - k + 1)):
                return True
        return False
