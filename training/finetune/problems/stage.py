"""problems ধাপ: test-সহ Python সমস্যা নামানো, তারপর অন্য ভাষায় অনুবাদ করে চালিয়ে যাচাই।

লেখে: work_dir/problems/problems.jsonl (রাখা সমস্যা), rejected.jsonl (বাদ পড়া অনুবাদ আর কারণ),
report.json, report.md। মাঝপথে থেমে গেলে আবার চালান: আগে যেগুলো রাখা বা বাদ হয়েছে, সেগুলো আর লেখানো হয় না।
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.data.sources import Loader
from finetune.generate import ChatGenerate
from finetune.problems.load import LoadReport, load_python_problems
from finetune.problems.schema import Problem, append_problems, read_problems, repair_tail
from finetune.problems.translate import check_translation, parse_translation, translation_messages
from finetune.sandbox.backend import Backend

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProblemsReport:
    python: LoadReport | None  # None: Python সমস্যা আগের রানেই নামানো হয়েছিল
    translated: dict[str, int]
    rejected: dict[str, dict[str, int]]
    done_before: int
    sandbox_errors: int = 0  # এই রানে Docker-এর সমস্যায় যাচাই হয়নি; লেখা হয়নি, পরের রানে আবার চেষ্টা হবে


def _base(problem_id: str) -> str:
    return problem_id[: -len(":python")] if problem_id.endswith(":python") else problem_id


def _read_rejected(path: Path) -> list[dict]:
    if not path.exists():
        return []
    repair_tail(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_rejected(path: Path, rows: list[dict]) -> None:
    repair_tail(path)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _report_md(report: ProblemsReport, languages: list[str]) -> str:
    reasons = sorted({r for c in report.rejected.values() for r in c})
    lines = ["# problems report", ""]
    if report.python:
        lines += ["Python: " + ", ".join(f"{k} {v}" for k, v in asdict(report.python).items()), ""]
    lines += ["| language | kept | " + " | ".join(reasons) + " |", "|---|---:|" + "---:|" * len(reasons)]
    for lang in languages:
        rej = report.rejected.get(lang, {})
        lines.append(f"| {lang} | {report.translated.get(lang, 0)} | " + " | ".join(str(rej.get(r, 0)) for r in reasons) + " |")
    if report.sandbox_errors:
        lines += ["", f"sandbox error-এ যাচাই হয়নি: {report.sandbox_errors} (লেখা হয়নি, আবার চালালে চেষ্টা হবে)"]
    return "\n".join(lines) + "\n"


def run_problems(cfg: Config, loader: Loader, fetch_license: Callable[[str], object], backend: Backend,
                 generate: ChatGenerate) -> ProblemsReport:
    pc = cfg.problems
    out_dir = cfg.work_dir / "problems"
    out_dir.mkdir(parents=True, exist_ok=True)
    path, rejected_path = out_dir / "problems.jsonl", out_dir / "rejected.jsonl"

    existing = read_problems(path)
    python = [p for p in existing if p.language == "python"]
    load_report = None
    if not python:
        python, load_report = load_python_problems(cfg, loader, fetch_license, backend)
        if not python:
            raise EmptyStageError("no problems: check problems.sets (no test-backed Python problem survived)")
        append_problems(path, python)
        existing = read_problems(path)

    rejected_rows = _read_rejected(rejected_path)
    done = {p.id for p in existing} | {r["id"] for r in rejected_rows}

    # একই seed-এ প্রতিবার একই ক্রম, তাই আবার চালালে একই সমস্যাগুলোই বাছা হয়
    order = sorted(python, key=lambda p: p.id)
    random.Random(pc.seed).shuffle(order)
    jobs: list[tuple[Problem, str]] = []
    done_before = 0
    for lang in pc.languages:
        for p in order[: pc.per_language]:
            if f"{_base(p.id)}:{lang}" in done:
                done_before += 1
            else:
                jobs.append((p, lang))
    log.info("problems: %d Python problems, %d translations to do, %d done before", len(python), len(jobs), done_before)

    sandbox_errors = 0
    for start in range(0, len(jobs), pc.chunk_size):
        chunk = jobs[start:start + pc.chunk_size]
        replies = generate([translation_messages(p, lang) for p, lang in chunk], 1)

        def judge(item):
            (p, lang), reply = item
            tid = f"{_base(p.id)}:{lang}"
            if reply is None:
                return tid, lang, p, None, "truncated"
            parts = parse_translation(reply)
            if parts is None:
                return tid, lang, p, None, "unparsable"
            reason = check_translation(p, lang, parts, backend)
            return tid, lang, p, parts, reason

        with ThreadPoolExecutor(max_workers=cfg.sandbox.workers) as pool:
            verdicts = list(pool.map(judge, zip(chunk, [r[0] for r in replies])))
        kept, rejected, errors = [], [], 0
        for tid, lang, p, parts, reason in verdicts:
            if reason == "sandbox_error":
                errors += 1
            elif reason is None:
                kept.append(Problem(id=tid, source=p.source, language=lang, prompt=parts["task"], tests=parts["tests"],
                                    entry_point=None, signature=parts["signature"], reference=parts["solution"],
                                    origin=p.id))
            else:
                rejected.append({"id": tid, "language": lang, "origin": p.id, "reason": reason})
        append_problems(path, kept)
        _append_rejected(rejected_path, rejected)
        sandbox_errors += errors
        if errors:
            log.warning("problems: %d translation checks hit a sandbox error; they will be retried on the next run", errors)
        if errors * 2 > len(chunk):
            raise RuntimeError(f"sandbox errors in {errors} of {len(chunk)} translation checks (is Docker running?): "
                               f"they were not recorded, run the stage again to retry them")
        log.info("problems: %d/%d translations checked", min(start + pc.chunk_size, len(jobs)), len(jobs))

    final = read_problems(path)
    translated = {lang: 0 for lang in pc.languages}
    for p in final:
        if p.language in translated:
            translated[p.language] += 1
    reasons: dict[str, Counter] = defaultdict(Counter)
    for r in _read_rejected(rejected_path):
        reasons[r["language"]][r["reason"]] += 1
    report = ProblemsReport(python=load_report, translated=translated,
                            rejected={lang: dict(reasons[lang]) for lang in pc.languages}, done_before=done_before,
                            sandbox_errors=sandbox_errors)
    (out_dir / "report.json").write_text(json.dumps(
        {"python": asdict(load_report) if load_report else None, "translated": translated,
         "rejected": report.rejected, "done_before": done_before, "sandbox_errors": sandbox_errors}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_report_md(report, pc.languages), encoding="utf-8")
    return report
