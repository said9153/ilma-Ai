"""বাংলা পরীক্ষা: মডেল বাংলায় কোড বোঝাতে, error ব্যাখ্যা করতে আর কোড লিখতে পারে কি না।

একটা উত্তর "ভালো" যদি লেখার অংশ (কোড বাদে) যথেষ্ট বাংলা হয়, আর প্রশ্নে test থাকলে কোডও pass করে।
লেখে: work_dir/eval/<model>/bangla.jsonl; মাঝপথে থামলে আবার চালালে বাকিগুলো করে।
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from finetune.bangla.check import bangla_ratio
from finetune.config import Config, ConfigError
from finetune.eval.passk import RowScore, _append, _read, _sandbox_abort
from finetune.generate import ChatGenerate
from finetune.sandbox.backend import Backend
from finetune.sandbox.harness import run_tests
from finetune.sandbox.program import extract_code
from finetune.sandbox.runners import runner_for

KINDS = ("write", "explain", "error")


@dataclass(frozen=True)
class BanglaQuestion:
    id: str
    kind: str
    language: str
    question: str
    tests: str | None


def _qhash(q: BanglaQuestion) -> str:
    """প্রশ্ন বা test বদলালে (সেট ঠিক করার পর) পুরনো উত্তর আর গোনা হয় না।"""
    import hashlib
    return hashlib.sha256(json.dumps([q.kind, q.language, q.question, q.tests]).encode("utf-8")).hexdigest()[:16]


def load_bangla_set(path: Path) -> list[BanglaQuestion]:
    out, seen = [], set()
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        q = BanglaQuestion(id=row["id"], kind=row["kind"], language=row["language"], question=row["question"],
                           tests=row.get("tests"))
        if q.kind not in KINDS:
            raise ConfigError(f"{path}:{n}: kind must be one of {KINDS}, got '{q.kind}'")
        if q.id in seen:
            raise ConfigError(f"{path}:{n}: duplicate id '{q.id}'")
        seen.add(q.id)
        out.append(q)
    return out


def score_bangla(cfg: Config, generate: ChatGenerate, model: str, backend: Backend) -> tuple[RowScore, dict]:
    if cfg.eval.bangla_set is None:
        return RowScore(0, 0, False), {}
    questions = load_bangla_set(cfg.eval.bangla_set)
    path = cfg.work_dir / "eval" / model / "bangla.jsonl"
    min_ratio = cfg.bangla.min_bangla_ratio

    def judge(item):
        q, reply = item
        ok_bn = reply is not None and bangla_ratio(reply) >= min_ratio
        status = None
        if q.tests:
            runner = runner_for(q.language)
            code = extract_code(reply, q.language) if reply else None
            status = "no_code" if code is None or runner is None else run_tests(backend, runner, code, q.tests).status
        return {"id": q.id, "h": _qhash(q), "response": reply, "bangla_ok": ok_bn, "status": status}

    hashes = {q.id: _qhash(q) for q in questions}
    done = {k: r for k, r in _read(path).items() if r.get("h") == hashes.get(k)}
    todo = [q for q in questions if q.id not in done]
    with ThreadPoolExecutor(max_workers=cfg.sandbox.workers) as pool:
        for start in range(0, len(todo), cfg.eval.chunk_size):
            chunk = todo[start:start + cfg.eval.chunk_size]
            replies = generate([[{"role": "system", "content": cfg.system_prompt},
                                 {"role": "user", "content": q.question}] for q in chunk], 1)
            rows = list(pool.map(judge, zip(chunk, [r[0] for r in replies])))
            _append(path, [r for r in rows if r["status"] != "error"])
            _sandbox_abort(sum(r["status"] == "error" for r in rows), len(rows))
    done = {k: r for k, r in _read(path).items() if r.get("h") == hashes.get(k)}
    missing = [q.id for q in questions if q.id not in done]
    if missing:
        raise RuntimeError(f"bangla {model}: {len(missing)} answers hit sandbox errors and were not scored: "
                           f"run the stage again")
    rows = [done[q.id] for q in questions]
    good = sum(1 for q, r in zip(questions, rows) if r["bangla_ok"] and (not q.tests or r["status"] == "pass"))
    with_tests = [r for q, r in zip(questions, rows) if q.tests]
    counts = {"bangla_ok": sum(r["bangla_ok"] for r in rows), "tests_ok": sum(r["status"] == "pass" for r in with_tests),
              "tests_total": len(with_tests)}
    return RowScore(passed=good, total=len(questions), measured=bool(questions)), counts
