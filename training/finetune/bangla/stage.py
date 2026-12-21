"""`bangla` ধাপ: SFT ডেটার একটা অংশের উত্তরের ব্যাখ্যা বাংলায় নতুন করে লেখানো, কোড অপরিবর্তিত রেখে।

পড়ে: work_dir/data/sft.jsonl
লেখে: work_dir/bangla/bangla.jsonl, review.md (মানুষ পড়ে দেখার নমুনা), report.json
আসল লেখানো হয় GPU মেশিনে vLLM দিয়ে (vllm_generate); test-এ নকল generate দেওয়া হয়।
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import asdict, dataclass
from typing import Callable

from finetune.bangla.check import bangla_ratio, same_code, split_prose
from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import Example, read_jsonl, write_jsonl

log = logging.getLogger("finetune.bangla")

Generate = Callable[[list[str]], list[str]]

REWRITE_PROMPT = (
    "Rewrite the following answer for Bengali-speaking programmers. Write the explanation in natural, "
    "clear Bengali, the way a senior software engineer from Bangladesh would explain it to a colleague. "
    "Keep every fenced code block and every piece of inline code exactly as is: do not change, fix, "
    "translate, reorder or drop any code. Keep technical terms in English where Bengali programmers "
    "usually do (function, variable, loop, API). Output only the rewritten answer, nothing else.\n\n"
)

# এর চেয়ে বেশি বাংলা থাকলে উত্তরটা আগেই বাংলা ধরা হয়, নতুন করে লেখানো হয় না
_ALREADY_BANGLA = 0.2


@dataclass
class BanglaReport:
    selected: int = 0
    kept: int = 0
    code_changed: int = 0
    not_bangla: int = 0
    empty: int = 0


def _candidates(cfg: Config) -> list[Example]:
    path = cfg.work_dir / "data" / "sft.jsonl"
    if not path.exists():
        raise EmptyStageError(f"run the data stage first: {path} not found")
    out = []
    for d in read_jsonl(path):
        ex = Example.from_dict(d)
        answer = ex.answer()
        if "#r" in ex.id or not split_prose(answer).strip():
            continue
        if bangla_ratio(answer) >= _ALREADY_BANGLA:
            continue
        out.append(ex)
    return out


def _with_answer(ex: Example, answer: str) -> Example:
    messages = [dict(m) for m in ex.messages]
    messages[-1] = {"role": "assistant", "content": answer}
    return Example(id=f"{ex.id}#bn", source=f"{ex.source}+bangla", messages=messages, language=ex.language)


def _review_md(pairs: list[tuple[Example, Example]]) -> str:
    lines = ["# বাংলা উত্তর: নমুনা", "",
             "প্রতিটা পড়ে দেখুন: বাংলা স্বাভাবিক কি না, মানে ঠিক আছে কি না। খারাপ হলে সেই id-র সারি "
             "bangla.jsonl থেকে মুছে তারপর sft চালান।", ""]
    for old, new in pairs:
        lines += [f"### {new.id}", "", "**আগে:**", "", old.answer(), "", "**এখন:**", "", new.answer(), ""]
    return "\n".join(lines)


def run_bangla(cfg: Config, generate: Generate) -> BanglaReport:
    bc = cfg.bangla
    candidates = _candidates(cfg)
    rng = random.Random(bc.seed)
    chosen = rng.sample(candidates, round(bc.share * len(candidates)))
    report = BanglaReport(selected=len(chosen))

    replies = generate([f"{REWRITE_PROMPT}ANSWER:\n{ex.answer()}" for ex in chosen]) if chosen else []
    kept: list[tuple[Example, Example]] = []
    for ex, reply in zip(chosen, replies):
        reply = (reply or "").strip()
        if not reply:
            report.empty += 1
        elif not same_code(ex.answer(), reply):
            report.code_changed += 1
        elif bangla_ratio(reply) < bc.min_bangla_ratio:
            report.not_bangla += 1
        else:
            kept.append((ex, _with_answer(ex, reply)))
    report.kept = len(kept)

    out = cfg.work_dir / "bangla"
    write_jsonl(out / "bangla.jsonl", (new.to_dict() for _, new in kept))
    sample = rng.sample(kept, min(bc.review_samples, len(kept)))
    (out / "review.md").write_text(_review_md(sample), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    log.info("bangla: %s", asdict(report))
    return report


def vllm_generate(cfg: Config) -> Generate:
    """GPU মেশিনে vLLM দিয়ে আসল লেখানো। vllm না থাকলে ImportError।"""
    from vllm import LLM, SamplingParams

    llm = LLM(model=cfg.bangla.model)
    params = SamplingParams(temperature=0.3, max_tokens=cfg.bangla.max_tokens)

    def generate(prompts: list[str]) -> list[str]:
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        return [o.outputs[0].text for o in llm.chat(conversations, params)]

    return generate
