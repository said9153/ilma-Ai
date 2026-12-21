"""test-সহ Python সমস্যা নামানো: লাইসেন্স → মূল্যায়নের প্রশ্নের সাথে মিল বাদ → duplicate বাদ → reference চালিয়ে যাচাই।"""

from __future__ import annotations

import hashlib
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

from finetune.config import Config, DatasetSpec
from finetune.data.contamination import ContaminationIndex
from finetune.data.license import check_licenses
from finetune.data.pipeline import EmptyStageError
from finetune.data.sources import Loader, iter_examples, iter_rows
from finetune.problems.schema import Problem
from finetune.sandbox.backend import Backend
from finetune.sandbox.harness import run_tests
from finetune.sandbox.runners import RUNNERS

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadReport:
    loaded: int
    malformed: int
    contaminated: int
    duplicates: int
    failed_check: int
    kept: int


def _text(row: dict, key: str) -> str | None:
    value = row.get(key)
    if isinstance(value, list):
        value = "\n".join(str(v).strip() for v in value if str(v).strip())
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _to_problem(spec: DatasetSpec, row_id: str, row: dict) -> Problem | None:
    f = spec.fields
    prompt = _text(row, f.get("prompt", "prompt"))
    tests = _text(row, f.get("tests", "tests"))
    if not prompt or not tests:
        return None
    return Problem(id=f"{row_id}:python", source=spec.name, language="python", prompt=prompt, tests=tests,
                   entry_point=_text(row, f.get("entry_point", "entry_point")), signature=None,
                   reference=_text(row, f.get("reference", "reference")), origin=None)


def _key(prompt: str) -> str:
    return hashlib.sha256(" ".join(prompt.split()).encode("utf-8")).hexdigest()


def load_python_problems(cfg: Config, loader: Loader, fetch_license: Callable[[str], object],
                         backend: Backend) -> tuple[list[Problem], LoadReport]:
    sets = cfg.problems.sets
    # ১. লাইসেন্স: কিছু নামানোর আগেই
    check_licenses(sets, fetch_license)

    # ২. মূল্যায়নের প্রশ্ন, যাতে অনুবাদ হয়ে ১৭টা ভাষায় ছড়িয়ে না পড়ে
    eval_texts: list[str] = []
    for spec in cfg.eval_sets:
        found = [ex.text() for ex in iter_examples(spec, loader) if ex is not None]
        if not found:
            raise EmptyStageError(f"eval set '{spec.name}' yielded no parsed rows (check its fields)")
        eval_texts += found
    contamination = ContaminationIndex(eval_texts, cfg.clean.contamination_ngram)

    loaded = malformed = contaminated = duplicates = 0
    seen: set[str] = set()
    candidates: list[Problem] = []
    for spec in sets:
        for row_id, row in iter_rows(spec, loader):
            loaded += 1
            p = _to_problem(spec, row_id, row)
            if p is None:
                malformed += 1
                continue
            if contamination.is_contaminated(p.prompt + "\n" + p.tests):
                contaminated += 1
                continue
            key = _key(p.prompt)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            candidates.append(p)

    # ৩. reference থাকলে চালিয়ে দেখা: ঠিক সমাধান test পাস না করলে test-ই ভুল
    runner = RUNNERS["python"]

    def check(p: Problem) -> str:
        if p.reference is None:
            return "pass"
        return run_tests(backend, runner, p.reference, p.tests).status

    with ThreadPoolExecutor(max_workers=cfg.sandbox.workers) as pool:
        statuses = list(pool.map(check, candidates))
    errors = statuses.count("error")
    if errors:
        # চুপচাপ বাদ দিলে আর কখনো ফিরে আসত না; থামলে আবার চালালে সব আবার যাচাই হয়
        raise RuntimeError(f"sandbox errors while checking {errors} of {len(candidates)} Python problems "
                           f"(is Docker running?): nothing was written, run the stage again")
    kept = [p for p, status in zip(candidates, statuses) if status == "pass"]
    report = LoadReport(loaded=loaded, malformed=malformed, contaminated=contaminated, duplicates=duplicates,
                        failed_check=len(candidates) - len(kept), kept=len(kept))
    log.info("problems: %s", report)
    return kept, report
