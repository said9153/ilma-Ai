"""কোড চালানোর ফল থেকে DPO-র জোড়া: একই সমস্যার pass করা উত্তর "ভালো", fail করা "খারাপ"।

"খারাপ" হতে পারে শুধু fail, timeout আর no_code। error (Docker-এর সমস্যা) আর unsupported উত্তর সম্পর্কে
কিছুই বলে না, তাই কখনো জোড়ায় যায় না। সব pass বা সব fail হলে সেই সমস্যা বাদ (spec ৫.৪)।
"""

from __future__ import annotations

import json
import logging
import random
from collections import defaultdict
from dataclasses import asdict, dataclass

from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import read_jsonl, write_jsonl
from finetune.problems.schema import repair_tail

log = logging.getLogger(__name__)

CHOSEN = {"pass"}
REJECTED = {"fail", "timeout", "no_code"}


@dataclass(frozen=True)
class PairReport:
    problems: int
    mixed: int
    all_pass: int
    all_fail: int
    no_usable: int
    pairs_train: int
    pairs_val: int
    by_language: dict[str, dict[str, int]]


def _norm(text: str) -> str:
    return " ".join(text.split())


def _pairs_for(good: list[str], bad: list[str], k: int, rng: random.Random) -> list[tuple[str, str]]:
    good, bad = good[:], bad[:]
    rng.shuffle(good)
    rng.shuffle(bad)
    count = min(k, max(len(good), len(bad)))
    return [(good[i % len(good)], bad[i % len(bad)]) for i in range(count)]


def _report_md(report: PairReport) -> str:
    cols = ("problems", "mixed", "all_pass", "all_fail", "pairs", "samples", "passed")
    lines = ["# DPO pairs", "", f"train pairs: {report.pairs_train}, val pairs: {report.pairs_val}", "",
             "| language | " + " | ".join(cols) + " | pass rate |", "|---|" + "---:|" * (len(cols) + 1)]
    for lang, c in report.by_language.items():
        rate = c["passed"] / c["samples"] if c["samples"] else 0.0
        lines.append(f"| {lang} | " + " | ".join(str(c[k]) for k in cols) + f" | {rate:.1%} |")
    return "\n".join(lines) + "\n"


def build_pairs(cfg: Config) -> PairReport:
    dc = cfg.dpo
    samples_path = cfg.work_dir / "sample" / "samples.jsonl"
    results_path = cfg.work_dir / "execute" / "results.jsonl"
    if not results_path.exists() or not samples_path.exists():
        raise EmptyStageError(f"run the execute stage first: {results_path} not found")
    repair_tail(results_path)
    status = {r["id"]: r["status"] for r in read_jsonl(results_path)}

    groups: dict[str, list[dict]] = defaultdict(list)
    missing = 0
    for s in read_jsonl(samples_path):
        if s["id"] not in status:
            missing += 1
            continue
        groups[s["problem_id"]].append(s)
    if missing:
        log.warning("dpo: %d samples have no execute result and are ignored", missing)

    stats: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(
        ("problems", "mixed", "all_pass", "all_fail", "pairs", "samples", "passed"), 0))
    per_problem: dict[str, list[dict]] = {}
    counts = dict.fromkeys(("mixed", "all_pass", "all_fail", "no_usable"), 0)
    rng = random.Random(dc.seed)
    for pid in sorted(groups):
        rows = sorted(groups[pid], key=lambda r: r["id"])
        lang = rows[0]["language"]
        st = stats[lang]
        st["problems"] += 1
        st["samples"] += len(rows)
        st["passed"] += sum(status[r["id"]] in CHOSEN for r in rows)
        # একই লেখা (space বাদে) pass আর fail দুই দিকে থাকলে test অস্থির: দুই দিক থেকেই বাদ
        sides: dict[str, set[str]] = defaultdict(set)
        text_of: dict[str, str] = {}
        for r in rows:
            s = status[r["id"]]
            side = "good" if s in CHOSEN else "bad" if s in REJECTED else None
            if side:
                key = _norm(r["response"])
                sides[key].add(side)
                text_of.setdefault(key, r["response"])
        good = [text_of[k] for k, v in sides.items() if v == {"good"}]
        bad = [text_of[k] for k, v in sides.items() if v == {"bad"}]
        if good and bad:
            kind = "mixed"
        elif good:
            kind = "all_pass"
        elif bad:
            kind = "all_fail"
        else:
            kind = "no_usable"
        counts[kind] += 1
        if kind != "no_usable":
            st[kind] += 1
        if kind != "mixed":
            continue
        prompt = [{"role": "system", "content": cfg.system_prompt}, {"role": "user", "content": rows[0]["prompt"]}]
        per_problem[pid] = [
            {"id": f"{pid}:p{i}", "problem_id": pid, "language": lang, "prompt": prompt,
             "chosen": [{"role": "assistant", "content": g}], "rejected": [{"role": "assistant", "content": b}]}
            for i, (g, b) in enumerate(_pairs_for(good, bad, dc.pairs_per_problem, rng))]
        st["pairs"] += len(per_problem[pid])

    if not per_problem:
        raise EmptyStageError("no pairs: every problem was all-pass or all-fail (or had no usable answers)")

    # train আর val ভাগ সমস্যা ধরে, যাতে একই সমস্যা দুই দিকে না থাকে
    ids = sorted(per_problem)
    random.Random(dc.seed).shuffle(ids)
    n_val = round(len(ids) * dc.val_fraction)
    if dc.val_fraction > 0 and len(ids) >= 2:
        n_val = max(1, n_val)
    val_ids = set(ids[:n_val])
    train = [p for pid in sorted(per_problem) if pid not in val_ids for p in per_problem[pid]]
    val = [p for pid in sorted(per_problem) if pid in val_ids for p in per_problem[pid]]

    out = cfg.work_dir / "dpo"
    write_jsonl(out / "pairs_train.jsonl", train)
    write_jsonl(out / "pairs_val.jsonl", val)
    report = PairReport(problems=len(groups), mixed=counts["mixed"], all_pass=counts["all_pass"],
                        all_fail=counts["all_fail"], no_usable=counts["no_usable"], pairs_train=len(train),
                        pairs_val=len(val), by_language={k: stats[k] for k in sorted(stats)})
    (out / "pairs_report.json").write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "pairs_report.md").write_text(_report_md(report), encoding="utf-8")
    log.info("dpo pairs: %d train, %d val from %d mixed problems", len(train), len(val), counts["mixed"])
    return report
