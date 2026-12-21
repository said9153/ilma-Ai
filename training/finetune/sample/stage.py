"""sample ধাপ: SFT adapter দিয়ে প্রতিটা সমস্যার n-টা উত্তর লেখানো।

পড়ে: work_dir/problems/problems.jsonl আর SFT adapter। লেখে: work_dir/sample/samples.jsonl, প্রতি chunk শেষে।
মাঝপথে থেমে গেলে আবার চালান: যেসব সমস্যার উত্তর আগেই আছে, সেগুলো আর লেখানো হয় না।
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.generate import ChatGenerate
from finetune.problems.schema import read_problems, repair_tail
from finetune.sample.prompt import build_messages, user_message

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SampleReport:
    problems: int
    done_before: int
    written: int
    truncated: int


def adapter_path(cfg: Config) -> Path:
    path = Path(cfg.sample.adapter) if cfg.sample.adapter else cfg.work_dir / "sft" / "adapter"
    if not path.is_absolute():
        path = cfg.work_dir / path
    if not path.exists():
        raise EmptyStageError(f"run the sft stage first: {path} not found")
    return path


def run_sample(cfg: Config, generate: ChatGenerate) -> SampleReport:
    sc = cfg.sample
    problems_path = cfg.work_dir / "problems" / "problems.jsonl"
    if not problems_path.exists():
        raise EmptyStageError(f"run the problems stage first: {problems_path} not found")
    adapter_path(cfg)
    problems = read_problems(problems_path)
    # একই seed-এ একই ক্রম; max_problems দিলে সব ভাষা থেকে মিশিয়ে নেওয়া হয়
    random.Random(sc.seed).shuffle(problems)
    if sc.max_problems is not None:
        problems = problems[: sc.max_problems]

    out_path = cfg.work_dir / "sample" / "samples.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(out_path)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["problem_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [p for p in problems if p.id not in done]
    done_before = len(problems) - len(todo)
    log.info("sample: %d problems, %d done before, %d to write (n=%d)", len(problems), done_before, len(todo), sc.n)

    written = truncated = 0
    for start in range(0, len(todo), sc.chunk_size):
        chunk = todo[start:start + sc.chunk_size]
        replies = generate([build_messages(p, cfg.system_prompt) for p in chunk], sc.n)
        lines = []
        for p, answers in zip(chunk, replies):
            for k, text in enumerate(answers):
                if text is None:  # max_tokens-এ কাটা পড়েছে
                    truncated += 1
                    continue
                lines.append({"id": f"{p.id}:s{k}", "problem_id": p.id, "language": p.language,
                              "prompt": user_message(p), "response": text, "tests": p.tests})
        with out_path.open("a", encoding="utf-8") as f:
            for row in lines:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        written += len(lines)
        log.info("sample: %d/%d problems", min(start + sc.chunk_size, len(todo)), len(todo))

    report = SampleReport(problems=len(problems), done_before=done_before, written=written, truncated=truncated)
    (out_path.parent / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report
