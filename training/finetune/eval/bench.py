"""test-সহ benchmark (HumanEval+, MBPP+, MultiPL-E) লোড করা।

প্রতিটা প্রশ্ন একটা BenchProblem। সারি (row) মানে benchmark × ভাষা, যেমন "mpe:humaneval-cpp/c++"।
"""

from __future__ import annotations

import dataclasses
import json
import logging
from collections import defaultdict
from dataclasses import dataclass

from finetune.config import Config
from finetune.data.languages import canonical
from finetune.data.sources import Loader, iter_rows

log = logging.getLogger(__name__)

# MultiPL-E-র ভাষার সংক্ষিপ্ত নাম → আমাদের নাম (canonical-এর আগে)
MULTIPLE_LANGS = {"cpp": "c++", "cs": "c#", "go_test.go": "go", "jl": "julia", "js": "javascript", "pl": "perl",
                  "rb": "ruby", "rkt": "racket", "rs": "rust", "sh": "shell", "ts": "typescript"}


@dataclass(frozen=True)
class BenchProblem:
    id: str
    bench: str
    language: str
    prompt: str
    tests: str
    entry_point: str | None
    reference: str | None
    stop_tokens: list[str]


def _language(raw: str | None) -> str:
    if not raw:
        return "python"
    key = str(raw).strip().lower()
    return canonical(MULTIPLE_LANGS.get(key, key)) or "python"


def _text(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, list):
        return "\n".join(str(v) for v in value)
    return str(value)


def _stops(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return [value]
    return [str(v) for v in value] if isinstance(value, list) else []


def load_benchmarks(cfg: Config, loader: Loader) -> list[BenchProblem]:
    out: list[BenchProblem] = []
    skipped = 0
    for spec in cfg.eval.benchmarks:
        f = spec.fields
        for subset in spec.subsets or [None]:
            one = dataclasses.replace(spec, subsets=[subset] if subset else [])
            bench = f"{spec.name}:{subset}" if subset else spec.name
            for row_id, row in iter_rows(one, loader):
                prompt, tests = _text(row.get(f.get("prompt", "prompt"))), _text(row.get(f.get("tests", "tests")))
                if not prompt or not prompt.strip() or not tests or not tests.strip():
                    skipped += 1
                    continue
                lang_raw = row.get(f["language"]) if "language" in f else (subset.rsplit("-", 1)[-1] if subset else None)
                out.append(BenchProblem(
                    id=row_id, bench=bench, language=_language(lang_raw), prompt=prompt, tests=tests,
                    entry_point=_text(row.get(f["entry_point"])) if "entry_point" in f else None,
                    reference=_text(row.get(f["reference"])) if "reference" in f else None,
                    stop_tokens=_stops(row.get(f["stop_tokens"])) if "stop_tokens" in f else []))
    if skipped:
        log.info("benchmarks: %d rows without a prompt or tests skipped", skipped)
    limit = cfg.eval.max_problems
    if limit is None:
        return out
    groups: dict[tuple[str, str], list[BenchProblem]] = defaultdict(list)
    for p in out:
        groups[(p.bench, p.language)].append(p)

    def order(p: BenchProblem):
        head, _, tail = p.id.rpartition(":")
        return (head, int(tail) if tail.isdigit() else 0, p.id)
    return [p for key in groups for p in sorted(groups[key], key=order)[:limit]]
