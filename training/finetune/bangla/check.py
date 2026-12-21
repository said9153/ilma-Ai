"""বাংলায় নতুন করে লেখা উত্তর যাচাই: কোড হুবহু আছে কি না, আর লেখাটা আসলেই বাংলা কি না।"""

from __future__ import annotations

import re
import unicodedata

from finetune.data.quality import _FENCE, extract_code_blocks

_INLINE = re.compile(r"`[^`\n]+`")


def split_prose(text: str) -> str:
    """কোড ব্লক আর `inline code` বাদ দিয়ে শুধু লেখার অংশ।"""
    return _INLINE.sub(" ", _FENCE.sub(" ", text))


def bangla_ratio(text: str) -> float:
    """লেখার অংশের অক্ষরের মধ্যে কতটা বাংলা লিপির (U+0980–U+09FF)। অক্ষর না থাকলে 0।"""
    # বাংলার কার-চিহ্ন (া, ে) Unicode-এ "Mark", তাই L আর M দুটোই গোনা হয়
    letters = [c for c in split_prose(text) if unicodedata.category(c)[0] in "LM"]
    if not letters:
        return 0.0
    return sum("\u0980" <= c <= "\u09ff" for c in letters) / len(letters)


def same_code(original: str, rewritten: str) -> bool:
    """দুই লেখায় কোড ব্লকগুলো একই ক্রমে হুবহু এক কি না (ভাষার tag-এ শুধু ছোট/বড় হাতের পার্থক্য চলে)।"""
    def blocks(text: str) -> list[tuple[str, str]]:
        return [(tag, code.rstrip("\n")) for tag, code in extract_code_blocks(text)]
    return blocks(original) == blocks(rewritten)
