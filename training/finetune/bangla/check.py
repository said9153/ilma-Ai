"""বাংলায় নতুন করে লেখা উত্তর যাচাই: কোড হুবহু আছে কি না, আর লেখাটা আসলেই বাংলা কি না।"""

from __future__ import annotations

import re
import unicodedata

from finetune.data.quality import _FENCE, extract_code_blocks

_INLINE = re.compile(r"`[^`\n]+`")


def split_prose(text: str) -> str:
    """কোড ব্লক আর `inline code` বাদ দিয়ে শুধু লেখার অংশ।"""
    return _INLINE.sub(" ", _FENCE.sub(" ", text))


def script_ratio(text: str, lo: str, hi: str) -> float:
    """লেখার অংশের অক্ষরের মধ্যে কতটা lo–hi লিপির। অক্ষর না থাকলে 0।"""
    # কার-চিহ্ন (া, ে, ि) Unicode-এ "Mark", তাই L আর M দুটোই গোনা হয়
    letters = [c for c in split_prose(text) if unicodedata.category(c)[0] in "LM"]
    if not letters:
        return 0.0
    return sum(lo <= c <= hi for c in letters) / len(letters)


def bangla_ratio(text: str) -> float:
    """লেখার অংশের অক্ষরের মধ্যে কতটা বাংলা লিপির (U+0980–U+09FF)। অক্ষর না থাকলে 0।"""
    return script_ratio(text, "\u0980", "\u09ff")


def devanagari_ratio(text: str) -> float:
    """লেখার অংশের অক্ষরের মধ্যে কতটা দেবনাগরী (হিন্দি) লিপির (U+0900–U+097F)।"""
    return script_ratio(text, "\u0900", "\u097f")


# ইংরেজি অক্ষরে লেখা বাংলার পরিচিত শব্দ; ইংরেজিতে প্রায় আসে না এমনগুলোই রাখা
BANGLISH_WORDS = frozenset("""
ami amra amar amake apni apnar apnake tumi tomar tomake ora tara tader ei oi eta ota ekta ekti ta ti
gulo guli kore korte korbe kora koro korun korchhe korche korbo korben korle hoy hobe hoye holo hocche
hochchhe ache achhe nei ki keno kivabe kibhabe kothay kokhon jodi tahole kintu ar theke diye jonno
moto mane shudhu sudhu abar tarpor tokhon notun purono dey deya dite nite niye nao bole bolo dekho
dekhun likhte likho chalao chalan lage lagbe jay jabe pare parbe thakbe thake thik bhul bhalo
ekhane okhane kaj er te ke
korsi korchi korar kori korbi kortesi kortese korlam ase nai valo vul kno kemne ekhon dorkar
karon jate kono shob sob hoise lagse upay bujhtesi bujhi bujhte bujhchi parsi parchi parina dekhte jani
chai chaile ashche ashe
""".split())
_WORD = re.compile(r"[a-z]+")


def banglish_score(text: str) -> tuple[int, float]:
    """কোড বাদে লেখায় কয়টা শব্দ পরিচিত Banglish, আর মোট শব্দের কত ভাগ।"""
    words = _WORD.findall(split_prose(text).lower())
    hits = sum(w in BANGLISH_WORDS for w in words)
    return hits, (hits / len(words) if words else 0.0)


def is_language(text: str, lang: str, min_ratio: float) -> bool:
    """লেখাটা চাওয়া ভাষায় কি না: bn আর hi লিপি দেখে, banglish ইংরেজি অক্ষর আর পরিচিত শব্দ দেখে।"""
    if lang == "bn":
        return bangla_ratio(text) >= min_ratio
    if lang == "hi":
        return devanagari_ratio(text) >= min_ratio
    if lang == "banglish":
        if bangla_ratio(text) >= 0.05 or devanagari_ratio(text) >= 0.05:
            return False
        hits, share = banglish_score(text)
        # ta, ke, er-এর মতো ছোট শব্দ ইংরেজিতেও আসে, তাই অন্তত একটা ৩+ অক্ষরের Banglish শব্দ লাগে
        strong = sum(w in BANGLISH_WORDS and len(w) >= 3 for w in _WORD.findall(split_prose(text).lower()))
        return strong >= 1 and hits >= 2 and share >= 0.15
    raise ValueError(f"unknown language: {lang}")


def same_code(original: str, rewritten: str) -> bool:
    """দুই লেখায় কোড ব্লকগুলো একই ক্রমে হুবহু এক কি না (ভাষার tag-এ শুধু ছোট/বড় হাতের পার্থক্য চলে)।"""
    def blocks(text: str) -> list[tuple[str, str]]:
        return [(tag, code.rstrip("\n")) for tag, code in extract_code_blocks(text)]
    return blocks(original) == blocks(rewritten)
