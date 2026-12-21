"""মডেলের উত্তর থেকে সমাধানের কোড বের করা, আর তার পরে সমস্যার test জুড়ে চালানোর প্রোগ্রাম বানানো।"""

from __future__ import annotations

from finetune.data.languages import canonical
from finetune.data.quality import extract_code_blocks


def extract_code(response: str, language: str) -> str | None:
    """যে ভাষা চাই তার প্রথম কোড ব্লক (```py, ```cpp-এর মতো নামও চলে); না থাকলে প্রথম tag-ছাড়া ব্লক; না হলে None।"""
    untagged = None
    for tag, code in extract_code_blocks(response):
        if not tag:
            untagged = code if untagged is None else untagged
        elif canonical(tag) == language:
            return code
    return untagged


def build_program(code: str, tests: str) -> str:
    return code.rstrip() + "\n\n" + tests.strip() + "\n"
