"""pass@1: প্রতিটা মডেল প্রতিটা প্রশ্নের একটা উত্তর লেখে (greedy), উত্তর test-সহ sandbox-এ চলে।

লেখে: work_dir/eval/<model>/answers.jsonl ({id, row, h, response}) আর results.jsonl ({id, row, h, status});
h = প্রশ্নের hash, প্রশ্ন বদলালে পুরনোটা আর গোনা হয় না।
মাঝপথে থেমে গেলে আবার চালান: যেগুলো লেখা হয়ে গেছে সেগুলো আর লেখানো বা চালানো হয় না।
Docker-এর সমস্যা (error) কখনো লেখা হয় না: তা উত্তরের দোষ না, পরের রানে আবার চলে।
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from finetune.config import Config
from finetune.eval.bench import BenchProblem
from finetune.eval.program import completion, eval_messages, program_tests, reference_program
from finetune.generate import ChatGenerate
from finetune.problems.schema import repair_tail
from finetune.sandbox.backend import Backend
from finetune.sandbox.harness import run_whole
from finetune.sandbox.runners import runner_for

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RowScore:
    passed: int
    total: int
    measured: bool

    @property
    def score(self) -> float:
        return 100.0 * self.passed / self.total if self.total else 0.0


def problem_hash(problem: BenchProblem) -> str:
    """প্রশ্নের prompt/test বদলালে (নতুন dataset revision) পুরনো উত্তর আর ফল বাতিল হয়।"""
    import hashlib
    text = json.dumps([problem.prompt, problem.tests, problem.stop_tokens, problem.entry_point])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def row_key(problem: BenchProblem) -> str:
    return f"{problem.bench}/{problem.language}"


def _read(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    repair_tail(path)
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {r["id"]: r for r in rows}


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(path)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _sandbox_abort(errors: int, total: int) -> None:
    if errors * 2 > total:
        raise RuntimeError(f"sandbox errors in {errors} of {total} runs (is Docker running?): "
                           f"they were not recorded, run the stage again to retry them")


def check_references(cfg: Config, problems: list[BenchProblem], backend: Backend) -> dict[str, float]:
    """benchmark-এর নিজের সমাধান pass করে কি না। না করলে harness বা image ভাঙা, মডেলের দোষ না।"""
    jobs = [(p, reference_program(p)) for p in problems if p.reference and runner_for(p.language)]
    if not jobs:
        return {}

    def run(job):
        p, program = job
        return row_key(p), run_whole(backend, runner_for(p.language), program, program_tests(p)).status

    with ThreadPoolExecutor(max_workers=cfg.sandbox.workers) as pool:
        statuses = list(pool.map(run, jobs))
    errors = sum(1 for _, s in statuses if s == "error")
    if errors:
        raise RuntimeError(f"sandbox errors in {errors} of {len(statuses)} reference checks (is Docker running?): "
                           f"run the stage again")
    counts: dict[str, Counter] = defaultdict(Counter)
    for row, status in statuses:
        counts[row][status == "pass"] += 1
    rates = {row: c[True] / (c[True] + c[False]) for row, c in counts.items()}
    bad = {row: rate for row, rate in rates.items() if rate < cfg.eval.gate.reference_min_pass}
    if bad:
        shown = ", ".join(f"{row} {rate:.0%}" for row, rate in sorted(bad.items()))
        raise RuntimeError(f"benchmark references fail ({shown}; need {cfg.eval.gate.reference_min_pass:.0%}): "
                           f"the harness or an image is broken (for example a missing library), not the model")
    return rates


def run_pass_at_1(cfg: Config, problems: list[BenchProblem], generate: ChatGenerate, model: str,
                  backend: Backend) -> dict[str, RowScore]:
    ec = cfg.eval
    out = cfg.work_dir / "eval" / model
    answers_path, results_path = out / "answers.jsonl", out / "results.jsonl"

    rows: dict[str, list[BenchProblem]] = defaultdict(list)
    for p in problems:
        rows[row_key(p)].append(p)
    measured = {row for row, ps in rows.items()
                if runner_for(ps[0].language) is not None and len(ps) >= ec.gate.min_problems}
    todo = [p for row in rows if row in measured for p in rows[row]]
    by_id = {p.id: p for p in todo}

    hashes = {p.id: problem_hash(p) for p in todo}
    answers = {k: a for k, a in _read(answers_path).items() if a.get("h") == hashes.get(k)}
    need = [p for p in todo if p.id not in answers]
    log.info("eval %s: %d problems in %d measured rows, %d answers to write", model, len(todo), len(measured), len(need))
    for start in range(0, len(need), ec.chunk_size):
        chunk = need[start:start + ec.chunk_size]
        replies = generate([eval_messages(p, cfg.system_prompt) for p in chunk], 1)
        _append(answers_path, [{"id": p.id, "row": row_key(p), "h": hashes[p.id], "response": r[0]}
                               for p, r in zip(chunk, replies)])
    answers = {k: a for k, a in _read(answers_path).items() if a.get("h") == hashes.get(k)}

    results = {k: r for k, r in _read(results_path).items() if r.get("h") == hashes.get(k)}
    pending = [a for a in answers.values() if a["id"] in by_id and a["id"] not in results]

    def run(answer):
        p = by_id[answer["id"]]
        program = completion(p, answer["response"])
        status = "no_code" if program is None else run_whole(backend, runner_for(p.language), program,
                                                             program_tests(p)).status
        return {"id": p.id, "row": row_key(p), "h": hashes[p.id], "status": status}

    with ThreadPoolExecutor(max_workers=cfg.sandbox.workers) as pool:
        for start in range(0, len(pending), ec.chunk_size):
            done = list(pool.map(run, pending[start:start + ec.chunk_size]))
            _append(results_path, [r for r in done if r["status"] != "error"])
            _sandbox_abort(sum(r["status"] == "error" for r in done), len(done))
    results = {k: r for k, r in _read(results_path).items() if r.get("h") == hashes.get(k)}

    missing = sum(1 for p in todo if p.id not in results)
    if missing:
        # অসম্পূর্ণ ফল দিয়ে gate ঠিক করা হয় না
        raise RuntimeError(f"eval {model}: {missing} answers hit sandbox errors and were not scored: run the stage again")
    scores = {}
    for row, ps in rows.items():
        passed = sum(1 for p in ps if results.get(p.id, {}).get("status") == "pass") if row in measured else 0
        scores[row] = RowScore(passed=passed, total=len(ps), measured=row in measured)
    return scores
