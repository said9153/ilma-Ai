"""একটা উদাহরণ কোন programming language-এর, তা ঠিক করা।"""

from __future__ import annotations

from collections import Counter

from finetune.data.languages import canonical
from finetune.data.quality import extract_code_blocks
from finetune.data.schema import Example


def detect_language(ex: Example) -> str:
    explicit = canonical(ex.language)
    if explicit:
        return explicit
    tags = [canonical(tag) for tag, _ in extract_code_blocks(ex.answer())]
    counts = Counter(t for t in tags if t)
    return counts.most_common(1)[0][0] if counts else "unknown"
