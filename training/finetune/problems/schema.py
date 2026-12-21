"""test-সহ একটা সমস্যা, আর problems.jsonl পড়া-লেখা।"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Problem:
    id: str
    source: str
    language: str
    prompt: str  # কী করতে হবে, সাধারণ ভাষায়
    tests: str  # harness.py-র নিয়মে লেখা test
    entry_point: str | None
    signature: str | None  # অনুবাদ হলে ওই ভাষার function-এর মাথা
    reference: str | None  # জানা সঠিক সমাধান (থাকলে)
    origin: str | None  # অনুবাদ হলে কোন Python সমস্যা থেকে

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Problem":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


def repair_tail(path: Path) -> None:
    """লেখার মাঝপথে থেমে গেলে শেষ সারি অর্ধেক থাকে: সেটা কেটে ফেলা।"""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    log.warning("dropping a partly written last line in %s", path)
    with path.open("r+b") as f:
        f.truncate(data.rfind(b"\n") + 1)


def read_problems(path: Path) -> list[Problem]:
    path = Path(path)
    if not path.exists():
        return []
    repair_tail(path)
    with path.open(encoding="utf-8") as f:
        return [Problem.from_dict(json.loads(line)) for line in f if line.strip()]


def append_problems(path: Path, problems: Iterable[Problem]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(path)
    n = 0
    with path.open("a", encoding="utf-8") as f:
        for p in problems:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
        f.flush()
    return n
