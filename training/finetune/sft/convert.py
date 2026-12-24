"""SFT উদাহরণ → TRL-এর prompt/completion সারি। TRL তখন prompt অংশে loss দেয় না, শুধু উত্তরে।"""

from __future__ import annotations

import json
from pathlib import Path

from finetune.data.schema import Example, read_jsonl


def to_prompt_completion(ex: Example) -> dict | None:
    """শেষ বার্তা assistant-এর আর অ-খালি হতে হবে, আর তার আগে অন্তত একটা user বার্তা। না হলে None।"""
    msgs = ex.messages
    if not msgs or msgs[-1].get("role") != "assistant" or not str(msgs[-1].get("content") or "").strip():
        return None
    if not any(m.get("role") == "user" for m in msgs[:-1]):
        return None
    return {"prompt": list(msgs[:-1]), "completion": [msgs[-1]]}


def load_rows(paths: list[Path]) -> tuple[list[dict], int]:
    """সব ফাইলের সারি ক্রমানুসারে, আর বাদ পড়া সারির সংখ্যা। না থাকা ফাইল এড়িয়ে যায়।"""
    rows, skipped = [], 0
    for path in paths:
        if not Path(path).exists():
            continue
        for d in read_jsonl(path):
            r = to_prompt_completion(Example.from_dict(d))
            if r is None:
                skipped += 1
            else:
                rows.append(r)
    return rows, skipped


def write_rows(paths: list[Path], out: Path) -> tuple[int, int]:
    """load_rows-এর মতোই, কিন্তু সারিগুলো RAM-এ না রেখে সরাসরি out ফাইলে লেখে। (লেখা, বাদ) সংখ্যা।"""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with out.open("w", encoding="utf-8") as f:
        for path in paths:
            if not Path(path).exists():
                continue
            for d in read_jsonl(path):
                r = to_prompt_completion(Example.from_dict(d))
                if r is None:
                    skipped += 1
                else:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    written += 1
    return written, skipped
