"""`bangla` ধাপ: SFT ডেটার একটা অংশের প্রশ্ন আর উত্তরের ব্যাখ্যা বাংলায় নতুন করে লেখানো, কোড অপরিবর্তিত রেখে।

প্রশ্নও বাংলা হয়, যাতে মডেল "যে ভাষায় প্রশ্ন, সে ভাষায় উত্তর" নিয়ম না ভাঙে।
পড়ে: work_dir/data/sft.jsonl
লেখে: work_dir/bangla/bangla.jsonl (chunk শেষ হলেই যোগ হয়), review.md, report.json
আবার চালালে আগে শেষ হওয়া উদাহরণ বাদ দিয়ে বাকিগুলো করে।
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
from finetune.data.schema import Example, read_jsonl

log = logging.getLogger("finetune.bangla")

# প্রতিটা prompt-এর উত্তর; None মানে max_tokens-এ কেটে গেছে (অসম্পূর্ণ)
Generate = Callable[[list[str]], list["str | None"]]

_RULES = (
    "Keep every fenced code block and every piece of inline code exactly as is: do not change, fix, "
    "translate, reorder or drop any code. Keep technical terms in English where Bengali programmers "
    "usually do (function, variable, loop, API). Output only the rewritten text, nothing else.\n\n"
)
REWRITE_PROMPT = (
    "Rewrite the following answer for Bengali-speaking programmers. Write the explanation in natural, "
    "clear Bengali, the way a senior software engineer from Bangladesh would explain it to a colleague. "
    + _RULES
)
QUESTION_PROMPT = (
    "Rewrite the following programming question in natural Bengali, the way a Bengali-speaking "
    "programmer would ask it. " + _RULES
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
    truncated: int = 0
    already_done: int = 0


def _question_index(ex: Example) -> int | None:
    for i in range(len(ex.messages) - 2, -1, -1):
        if ex.messages[i]["role"] == "user":
            return i
    return None


def _candidates(cfg: Config) -> list[Example]:
    path = cfg.work_dir / "data" / "sft.jsonl"
    if not path.exists():
        raise EmptyStageError(f"run the data stage first: {path} not found")
    out = []
    for d in read_jsonl(path):
        ex = Example.from_dict(d)
        answer = ex.answer()
        if "#r" in ex.id or not split_prose(answer).strip() or _question_index(ex) is None:
            continue
        if bangla_ratio(answer) >= _ALREADY_BANGLA:
            continue
        out.append(ex)
    return out


def _problem(original: str, reply: str | None, min_ratio: float) -> str | None:
    """বাদ দেওয়ার কারণ (report-এর ঘরের নাম), না হলে None।"""
    if reply is None:
        return "truncated"
    if not reply.strip():
        return "empty"
    if not same_code(original, reply):
        return "code_changed"
    # শুধু কোড-ওয়ালা প্রশ্নে বাংলা লেখার কিছু নেই, তখন ভাষা যাচাই হয় না
    if split_prose(original).strip() and bangla_ratio(reply) < min_ratio:
        return "not_bangla"
    return None


def _rewritten(ex: Example, question: str, answer: str) -> Example:
    messages = [dict(m) for m in ex.messages]
    messages[_question_index(ex)] = {"role": "user", "content": question}
    messages[-1] = {"role": "assistant", "content": answer}
    return Example(id=f"{ex.id}#bn", source=f"{ex.source}+bangla", messages=messages, language=ex.language)


def _review_md(pairs: list[tuple[Example, dict]]) -> str:
    lines = ["# বাংলা প্রশ্ন-উত্তর: নমুনা", "",
             "প্রতিটা পড়ে দেখুন: বাংলা স্বাভাবিক কি না, মানে ঠিক আছে কি না। খারাপ হলে সেই id-র সারি "
             "bangla.jsonl থেকে মুছে তারপর sft চালান।", ""]
    for old, new in pairs:
        new_ex = Example.from_dict(new)
        q = _question_index(old)
        lines += [f"### {new_ex.id}", "", "**প্রশ্ন আগে:**", "", old.messages[q]["content"], "",
                  "**প্রশ্ন এখন:**", "", new_ex.messages[q]["content"], "",
                  "**উত্তর আগে:**", "", old.answer(), "", "**উত্তর এখন:**", "", new_ex.answer(), ""]
    return "\n".join(lines)


def run_bangla(cfg: Config, generate: Generate) -> BanglaReport:
    bc = cfg.bangla
    candidates = _candidates(cfg)
    rng = random.Random(bc.seed)
    chosen = rng.sample(candidates, round(bc.share * len(candidates)))
    report = BanglaReport(selected=len(chosen))

    out = cfg.work_dir / "bangla"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bangla.jsonl"
    done = {d["id"].removesuffix("#bn") for d in read_jsonl(path)} if path.exists() else set()
    todo = [ex for ex in chosen if ex.id not in done]
    report.already_done = len(chosen) - len(todo)
    if not path.exists():
        path.write_text("", encoding="utf-8")

    for start in range(0, len(todo), bc.chunk_size):
        chunk = todo[start:start + bc.chunk_size]
        prompts = []
        for ex in chunk:
            prompts += [f"{QUESTION_PROMPT}QUESTION:\n{ex.messages[_question_index(ex)]['content']}",
                        f"{REWRITE_PROMPT}ANSWER:\n{ex.answer()}"]
        replies = generate(prompts)
        kept = []
        for i, ex in enumerate(chunk):
            q_reply, a_reply = replies[2 * i], replies[2 * i + 1]
            problem = (_problem(ex.messages[_question_index(ex)]["content"], q_reply, bc.min_bangla_ratio)
                       or _problem(ex.answer(), a_reply, bc.min_bangla_ratio))
            if problem:
                setattr(report, problem, getattr(report, problem) + 1)
            else:
                kept.append(_rewritten(ex, q_reply.strip(), a_reply.strip()))
        with path.open("a", encoding="utf-8") as f:
            for new in kept:
                f.write(json.dumps(new.to_dict(), ensure_ascii=False) + "\n")
        report.kept += len(kept)
        log.info("bangla: %d/%d done, %d kept so far", min(start + bc.chunk_size, len(todo)), len(todo), report.kept)

    by_id = {ex.id: ex for ex in candidates}
    written = [d for d in read_jsonl(path) if d["id"].removesuffix("#bn") in by_id]
    sample = rng.sample(written, min(bc.review_samples, len(written)))
    (out / "review.md").write_text(_review_md([(by_id[d["id"].removesuffix("#bn")], d) for d in sample]),
                                   encoding="utf-8")
    (out / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    log.info("bangla: %s", asdict(report))
    return report


def vllm_generate(cfg: Config) -> Generate:
    """GPU মেশিনে vLLM দিয়ে আসল লেখানো। vllm না থাকলে ImportError। max_tokens-এ কাটলে None।"""
    from vllm import LLM, SamplingParams

    bc = cfg.bangla
    llm = LLM(model=bc.model, tensor_parallel_size=bc.tensor_parallel_size,
              max_model_len=bc.max_model_len, gpu_memory_utilization=bc.gpu_memory_utilization)
    params = SamplingParams(temperature=0.3, max_tokens=bc.max_tokens)

    def generate(prompts: list[str]) -> list[str | None]:
        conversations = [[{"role": "user", "content": p}] for p in prompts]
        results = []
        for o in llm.chat(conversations, params):
            first = o.outputs[0]
            results.append(None if first.finish_reason == "length" else first.text)
        return results

    return generate
