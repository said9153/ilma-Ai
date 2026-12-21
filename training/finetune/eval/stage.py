"""eval ধাপ: benchmark (pass@1), বাংলা প্রশ্ন, held-out loss — তারপর gate আর report।

ক্রম: benchmark লোড → reference self-check (harness/image ঠিক আছে কি না) → loss (HF মডেল, তারপর
GPU খালি করা) → প্রতিটা মডেলের উত্তর আর পরীক্ষা → gate → eval/report.md, scores.json, gate.json।
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import logging
from pathlib import Path
from typing import Callable, Union

from finetune.config import Config
from finetune.data.pipeline import EmptyStageError
from finetune.data.sources import Loader
from finetune.eval.bangla import score_bangla
from finetune.eval.bench import load_benchmarks
from finetune.eval.gate import GateResult, decide, write_report
from finetune.eval.loss import language_losses
from finetune.eval.passk import check_references, run_pass_at_1
from finetune.generate import ChatGenerate
from finetune.sandbox.backend import Backend

log = logging.getLogger("finetune.eval")

Generators = Union[dict[str, ChatGenerate], Callable[[], dict[str, ChatGenerate]]]


def eval_adapters(cfg: Config) -> dict[str, Path | None]:
    """মাপা হবে এমন মডেল → adapter (base-এর None)। adapter না থাকলে সেই মডেল বাদ, log-এ লেখা।"""
    out: dict[str, Path | None] = {}
    for name in cfg.eval.models:
        if name == "base":
            out[name] = None
            continue
        path = cfg.work_dir / name / "adapter"
        if (path / "adapter_config.json").exists():
            out[name] = path
        else:
            log.info("eval: %s skipped, no adapter at %s", name, path)
    return out


def final_model(adapters: dict[str, Path | None]) -> str:
    for name in ("dpo", "sft"):
        if name in adapters:
            return name
    raise EmptyStageError("run the sft stage first: no sft or dpo adapter to evaluate "
                          "(or add sft/dpo to eval.models)")


def fingerprint(cfg: Config, adapter: Path | None) -> str:
    """মডেল আর উত্তর-সেটিংয়ের hash: adapter-এর ফাইল, base মডেল, system prompt, max_tokens।"""
    h = hashlib.sha256(json.dumps([cfg.base_model, cfg.system_prompt, cfg.eval.max_tokens, _ANSWER_FORMAT]).encode())
    if adapter is not None:
        for f in sorted(p for p in Path(adapter).rglob("*") if p.is_file()):
            h.update(str(f.relative_to(adapter)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


# completion বানানোর নিয়ম বা প্রশ্নের ভাষা বদলালে এটা বাড়ান, যাতে পুরনো উত্তর আবার লেখানো হয়
_ANSWER_FORMAT = 1


def _reset_if_changed(cfg: Config, model: str, fp: str) -> None:
    """মডেল বা সেটিং বদলালে (যেমন আবার train করা) এই মডেলের পুরনো উত্তর আর ফল মুছে নতুন করে।"""
    out = cfg.work_dir / "eval" / model
    manifest = out / "manifest.json"
    old = json.loads(manifest.read_text(encoding="utf-8")).get("fingerprint") if manifest.exists() else None
    if old != fp:
        stale = [f for f in ("answers.jsonl", "results.jsonl", "bangla.jsonl") if (out / f).exists()]
        if stale:
            log.info("eval: %s changed since the last run, old answers removed: %s", model, ", ".join(stale))
        for f in stale:
            (out / f).unlink()
    out.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval(cfg: Config, loader: Loader, backend: Backend, generators: Generators) -> GateResult:
    adapters = eval_adapters(cfg)
    final = final_model(adapters)
    (cfg.work_dir / "eval" / "gate.json").unlink(missing_ok=True)  # পুরনো রায় অন্য মডেলের হতে পারে
    prints = {m: fingerprint(cfg, p) for m, p in adapters.items()}
    for model, fp in prints.items():
        _reset_if_changed(cfg, model, fp)
    problems = load_benchmarks(cfg, loader)
    if problems:
        check_references(cfg, problems, backend)

    losses = language_losses(cfg, {m: p for m, p in adapters.items() if m != "base"})
    _free_gpu()  # vLLM GPU নেওয়ার আগে loss-এর মডেল ছেড়ে দেওয়া
    gens = generators() if callable(generators) else generators

    scores, bangla = {}, {}
    for model in adapters:
        rows = run_pass_at_1(cfg, problems, gens[model], model, backend) if problems else {}
        rows["bangla"], counts = score_bangla(cfg, gens[model], model, backend)
        scores[model] = rows
        if counts:
            bangla[model] = counts
        log.info("eval: %s done", model)

    result = dataclasses.replace(decide(scores, losses, cfg.eval.gate, final), fingerprint=prints[final])
    write_report(cfg, scores, losses, result, {"bangla": bangla})
    return result
