"""খারাপ উদাহরণ বাদ দেওয়া: খালি বা খুব ছোট উত্তর, খুব বড় লেখা, ভাঙা encoding, ভুল Python।"""

from __future__ import annotations

import ast
import re
import warnings

from finetune.config import CleanConfig
from finetune.data.schema import Example

_FENCE = re.compile(r"```([^\n`]*)\n(.*?)\n?```", re.DOTALL)
_BAD_CHARS = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    """```lang ... ``` ব্লকগুলো: (ছোট হাতের ভাষার tag, কোড)।"""
    return [(m.group(1).strip().lower(), m.group(2)) for m in _FENCE.finditer(text)]


def _python_ok(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def quality_problem(ex: Example, cfg: CleanConfig) -> str | None:
    """None মানে ঠিক আছে; নইলে সমস্যার নাম।"""
    answer = ex.answer()
    if not answer.strip():
        return "empty_answer"
    if len(answer) < cfg.min_chars:
        return "too_short"
    text = ex.text()
    if len(text) > cfg.max_chars:
        return "too_long"
    if _BAD_CHARS.search(text):
        return "bad_encoding"
    for lang, code in extract_code_blocks(answer):
        if lang in ("python", "py") and not _python_ok(code):
            return "python_syntax"
    return None
