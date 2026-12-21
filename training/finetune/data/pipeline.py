"""ডেটা ধাপ পুরোটা: লাইসেন্স → গোপন তথ্য → মান → duplicate → contamination → ভাষা → মিশ্রণ → ভাগ।

আউটপুট (work_dir/data/): sft.jsonl, val.jsonl, report.json, report.md
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Callable

from finetune.config import Config
from finetune.data.contamination import ContaminationIndex
from finetune.data.dedup import Deduper
from finetune.data.language import detect_language
from finetune.data.license import check_licenses
from finetune.data.mix import mix
from finetune.data.quality import quality_problem
from finetune.data.schema import Example, write_jsonl
from finetune.data.secrets import find_secrets
from finetune.data.sources import Loader, hf_fetch_license, hf_loader, iter_examples

STAGES = ("loaded", "skipped_malformed", "secrets", "quality", "duplicates", "contaminated")


class EmptyStageError(RuntimeError):
    """কোনো ধাপের পরে একটাও উদাহরণ বাকি না থাকলে।"""


@dataclass
class DataReport:
    counts: dict[str, int]
    languages: dict[str, dict[str, int]]
    train: int
    val: int


def _base_id(ex_id: str) -> str:
    return ex_id.split("#r")[0]


def _split(examples: list[Example], val_fraction: float) -> tuple[list[Example], list[Example]]:
    """শেষের দিকের উদাহরণ val-এ যায়; পুনরাবৃত্ত কপি কখনো val-এ যায় না, আর val-এর কপি train থেকে বাদ।"""
    if val_fraction <= 0:
        return examples, []
    originals = [e for e in examples if "#r" not in e.id]
    k = min(len(originals) - 1, max(1, round(val_fraction * len(examples))))
    if k <= 0:
        return examples, []
    val_ids = {e.id for e in originals[-k:]}
    val = [e for e in examples if e.id in val_ids]
    train = [e for e in examples if _base_id(e.id) not in val_ids]
    return train, val


def _report_md(report: DataReport) -> str:
    lines = ["# ডেটা রিপোর্ট", "", "| ধাপ | সংখ্যা |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in report.counts.items()]
    lines += ["", f"train: {report.train}, val: {report.val}", "",
              "| language | available | used | repeats |", "|---|---|---|---|"]
    for lang, s in sorted(report.languages.items(), key=lambda kv: -kv[1]["used"]):
        lines.append(f"| {lang} | {s['available']} | {s['used']} | {s['repeats']} |")
    return "\n".join(lines) + "\n"


def run_data(cfg: Config, loader: Loader | None = None,
             fetch_license: Callable[[str], str | None] | None = None) -> DataReport:
    loader = loader or hf_loader
    fetch_license = fetch_license or hf_fetch_license

    # ১. লাইসেন্স: কিছু নামানোর আগেই
    check_licenses(cfg.datasets + cfg.eval_sets, fetch_license)

    # ২. মূল্যায়নের প্রশ্নগুলো, যাতে ট্রেনিং ডেটা থেকে বাদ দেওয়া যায়
    eval_texts = [ex.text() for spec in cfg.eval_sets for ex in iter_examples(spec, loader) if ex]
    contamination = ContaminationIndex(eval_texts, cfg.clean.contamination_ngram)
    dedup = Deduper(cfg.clean.minhash_threshold, cfg.clean.minhash_perms)

    counts = dict.fromkeys(STAGES, 0)
    survivors = dict.fromkeys(STAGES, 0)  # প্রতিটা ধাপ পার হওয়া সংখ্যা
    kept: list[Example] = []

    # ৩. প্রতিটা উদাহরণ ক্রমানুসারে ছাঁকা
    for spec in cfg.datasets:
        for ex in iter_examples(spec, loader):
            counts["loaded"] += 1
            survivors["loaded"] += 1
            if ex is None:
                counts["skipped_malformed"] += 1
                continue
            survivors["skipped_malformed"] += 1
            text = ex.text()
            if find_secrets(text):
                counts["secrets"] += 1
                continue
            survivors["secrets"] += 1
            if quality_problem(ex, cfg.clean):
                counts["quality"] += 1
                continue
            survivors["quality"] += 1
            if dedup.seen(text):
                counts["duplicates"] += 1
                continue
            survivors["duplicates"] += 1
            if contamination.is_contaminated(text):
                counts["contaminated"] += 1
                continue
            survivors["contaminated"] += 1
            kept.append(ex)

    for stage in STAGES:
        if survivors[stage] == 0:
            raise EmptyStageError(f"no examples left after {stage}")
    counts["kept"] = len(kept)

    # ৪. ভাষা আর মিশ্রণ
    by_lang: dict[str, list[Example]] = defaultdict(list)
    for ex in kept:
        ex.language = detect_language(ex)
        by_lang[ex.language].append(ex)
    mixed, lang_stats = mix(dict(by_lang), cfg.mix)

    # ৫. system prompt, যাতে সার্ভারে চালানোর সময়ের আচরণ মেলে
    system = {"role": "system", "content": cfg.system_prompt}
    for ex in mixed:
        if not ex.messages or ex.messages[0]["role"] != "system":
            ex.messages = [system, *ex.messages]

    # ৬. ভাগ আর লেখা
    train, val = _split(mixed, cfg.mix.val_fraction)
    report = DataReport(counts=counts, languages=lang_stats, train=len(train), val=len(val))
    out = cfg.work_dir / "data"
    write_jsonl(out / "sft.jsonl", (e.to_dict() for e in train))
    write_jsonl(out / "val.jsonl", (e.to_dict() for e in val))
    (out / "report.json").write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(_report_md(report), encoding="utf-8")
    return report
