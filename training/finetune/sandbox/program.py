"""মডেলের উত্তর থেকে সমাধানের কোড বের করা। test-এর সাথে কীভাবে সাজানো হয়, তা harness.py-তে।"""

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
