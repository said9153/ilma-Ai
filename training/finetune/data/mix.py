"""ভাষা অনুযায়ী মিশ্রণ: বড় ভাষার ভাগ সীমিত (Python যেন সব দখল না করে), ছোট ভাষা সীমিত বার পুনরাবৃত্তি।"""

from __future__ import annotations

import random
from dataclasses import replace

from finetune.config import MixConfig
from finetune.data.schema import Example


def mix(by_lang: dict[str, list[Example]], cfg: MixConfig) -> tuple[list[Example], dict[str, dict[str, int]]]:
    rng = random.Random(cfg.seed)
    total = sum(len(v) for v in by_lang.values())
    cap = max(cfg.min_examples, int(cfg.cap_share * total))
    out: list[Example] = []
    stats: dict[str, dict[str, int]] = {}

    for lang in sorted(by_lang):
        items = list(by_lang[lang])
        rng.shuffle(items)
        items = items[:cap]
        used, repeats = list(items), 1
        if items and len(items) < cfg.min_examples:
            while repeats < cfg.max_repeat and len(used) < cfg.min_examples:
                repeats += 1
                need = cfg.min_examples - len(used)
                used += [replace(e, id=f"{e.id}#r{repeats}") for e in items[:need]]
        stats[lang] = {"available": len(by_lang[lang]), "used": len(used), "repeats": repeats}
        out += used

    rng.shuffle(out)
    return out, stats
