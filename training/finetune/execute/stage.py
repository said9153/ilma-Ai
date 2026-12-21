"""execute ধাপ: মডেলের প্রতিটা উত্তর sandbox-এ তার test-সহ চালিয়ে pass/fail লেখা।

পড়ে: work_dir/sample/samples.jsonl  (প্রতি সারি: id, problem_id, language, prompt, response, tests)
লেখে: work_dir/execute/results.jsonl (প্রতি সারি শেষ হওয়ামাত্র), report.json, report.md

মাঝপথে থেমে গেলে আবার চালান: results.jsonl-এ যেগুলো আছে সেগুলো আর চলে না।
status: pass | fail | timeout | error (Docker/পরিকাঠামোর সমস্যা, কখনো fail নয়) | no_code | unsupported
"""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import read_jsonl
from finetune.sandbox.backend import Backend, DockerBackend, LocalBackend
from finetune.sandbox.harness import assemble
from finetune.sandbox.program import extract_code
from finetune.sandbox.runners import image_ref, runner_for

log = logging.getLogger(__name__)

STATUSES = ("pass", "fail", "timeout", "error", "no_code", "unsupported")


@dataclass(frozen=True)
class ExecuteReport:
    total: int
    done_before: int
    by_language: dict[str, dict[str, int]]


def make_backend(cfg: Config) -> Backend:
    if cfg.sandbox.backend == "local":
        return LocalBackend(cfg.sandbox)
    return DockerBackend(cfg.sandbox)


def images_needed(cfg: Config) -> list[str]:
    """samples.jsonl-এ যেসব ভাষা আছে, তাদের Docker image (ফাইল না থাকলে খালি)।"""
    path = cfg.work_dir / "sample" / "samples.jsonl"
    if not path.exists():
        return []
    images = set()
    for row in read_jsonl(path):
        runner = runner_for(row.get("language"))
        if runner is not None:
            images.add(image_ref(runner, cfg.sandbox.registry))
    return sorted(images)


def _result_row(sample: dict, status: str, exit_code=None, seconds=0.0, stdout="", stderr="") -> dict:
    return {"id": sample["id"], "problem_id": sample["problem_id"], "language": sample["language"],
            "status": status, "exit_code": exit_code, "seconds": round(seconds, 3),
            "stdout": stdout, "stderr": stderr}


def _run_one(sample: dict, backend: Backend) -> dict:
    runner = runner_for(sample["language"])
    if runner is None:
        return _result_row(sample, "unsupported")
    code = extract_code(sample["response"], runner.language)
    if code is None:
        return _result_row(sample, "no_code")
    r = backend.run(runner, assemble(runner.language, code, sample["tests"]))
    return _result_row(sample, r.status, r.exit_code, r.seconds, r.stdout, r.stderr)


def _repair_tail(path: Path) -> None:
    """লেখার মাঝপথে থেমে গেলে শেষ সারি অর্ধেক থাকে: সেটা কেটে ফেলি, ওই sample আবার চলবে।"""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    keep = data.rfind(b"\n") + 1
    log.warning("execute: dropping a partly written last line in %s", path)
    with path.open("r+b") as f:
        f.truncate(keep)


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {row["id"] for row in read_jsonl(path)}


def _summarise(path: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    if path.exists():
        for row in read_jsonl(path):
            counts[row["language"]][row["status"]] += 1
    return {lang: dict(c) for lang, c in sorted(counts.items())}


def _report_md(by_language: dict[str, dict[str, int]]) -> str:
    lines = ["# execute report", "",
             "| language | " + " | ".join(STATUSES) + " | total |",
             "|---|" + "---:|" * (len(STATUSES) + 1)]
    for lang, c in by_language.items():
        cells = [str(c.get(s, 0)) for s in STATUSES]
        lines.append(f"| {lang} | " + " | ".join(cells) + f" | {sum(c.values())} |")
    return "\n".join(lines) + "\n"


def run_execute(cfg: Config, backend: Backend) -> ExecuteReport:
    samples_path = cfg.work_dir / "sample" / "samples.jsonl"
    if not samples_path.exists():
        raise EmptyStageError(f"run the sample stage first: {samples_path} not found")
    out_dir = cfg.work_dir / "execute"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    samples = list(read_jsonl(samples_path))
    _repair_tail(results_path)
    done = _done_ids(results_path)
    todo = [s for s in samples if s["id"] not in done]
    log.info("execute: %d samples, %d already done, %d to run", len(samples), len(samples) - len(todo), len(todo))

    # প্রতিটা সারি শেষ হওয়ামাত্র lock-এর ভেতরে লেখা ও flush হয়, তাই মাঝপথে থামলেও শেষ হওয়াগুলো থাকে
    lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=cfg.sandbox.workers)
    try:
        with results_path.open("a", encoding="utf-8") as out:
            def work(sample: dict) -> None:
                row = _run_one(sample, backend)
                with lock:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()

            for future in as_completed([pool.submit(work, s) for s in todo]):
                future.result()  # কোনো sample-এ অপ্রত্যাশিত exception হলে এখানেই থামে
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    by_language = _summarise(results_path)
    report = ExecuteReport(total=len(samples), done_before=len(samples) - len(todo), by_language=by_language)
    (out_dir / "report.json").write_text(
        json.dumps({"total": report.total, "done_before": report.done_before, "by_language": by_language},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(_report_md(by_language), encoding="utf-8")
    return report
