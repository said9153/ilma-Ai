"""`dpo` ধাপ: SFT adapter-টাকেই pass/fail জোড়া দিয়ে আরও ট্রেন করা।

পড়ে: work_dir/sft/adapter/, sample/samples.jsonl, execute/results.jsonl (জোড়া বানাতে)
লেখে: work_dir/dpo/pairs_*.jsonl (build_pairs), dpo/checkpoints/, dpo/adapter/, dpo/report.json

reference মডেল আলাদা করে লোড হয় না: PeftModel-এ adapter লোড করা অবস্থায় ref_model=None দিলে
TRL ওই adapter-এর একটা জমানো ("ref") কপি বানায়, তাই RAM-এ base একবারই থাকে।
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from finetune.config import Config, ConfigError
from finetune.data.pipeline import EmptyStageError
from finetune.dpo.pairs import build_pairs
from finetune.sft.train import RunStateError, _cuda, load_model

log = logging.getLogger("finetune.dpo")


@dataclass
class DpoReport:
    pairs_train: int
    pairs_val: int
    train_loss: float | None
    eval_loss: float | None
    reward_accuracy: float | None
    adapter: Path


def _number(value) -> float | None:
    return None if value is None or math.isnan(value) else float(value)


def build_dpo_trainer(cfg: Config, train_path: Path, val_path: Path | None):
    from datasets import load_dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer

    d, cuda = cfg.dpo, _cuda()
    base, tok = load_model(cfg.base_model, bf16=d.bf16, quantize_4bit=d.quantize_4bit, seed=d.seed)
    model = PeftModel.from_pretrained(base, str(cfg.work_dir / "sft" / "adapter"), is_trainable=True)
    args = DPOConfig(
        output_dir=str(cfg.work_dir / "dpo" / "checkpoints"),
        beta=d.beta, max_length=d.max_length,
        num_train_epochs=d.epochs, max_steps=d.max_steps,
        per_device_train_batch_size=d.batch_size, per_device_eval_batch_size=d.batch_size,
        gradient_accumulation_steps=d.grad_accum,
        # SFT-এর মতোই: transformers 5-এ warmup_ratio নেই, float warmup_steps অনুপাত ধরা হয়
        learning_rate=d.learning_rate, warmup_steps=float(d.warmup_ratio), lr_scheduler_type="cosine",
        logging_steps=d.logging_steps,
        bf16=d.bf16 and cuda, fp16=d.fp16 and cuda, use_cpu=not cuda, activation_checkpointing=cuda,
        eval_strategy="steps" if val_path else "no", eval_steps=d.eval_steps,
        save_strategy="steps", save_steps=d.save_steps, save_total_limit=d.save_total_limit,
        report_to="none", seed=d.seed,
    )

    def load(path: Path):
        return load_dataset("json", data_files=str(path), split="train")
    return DPOTrainer(model=model, ref_model=None, args=args, processing_class=tok,
                      train_dataset=load(train_path), eval_dataset=load(val_path) if val_path else None)


def run_dpo(cfg: Config, resume: bool = False) -> DpoReport:
    sft_adapter = cfg.work_dir / "sft" / "adapter"
    if not (sft_adapter / "adapter_config.json").exists():
        raise EmptyStageError(f"run the sft stage first: {sft_adapter} not found")
    if cfg.dpo.quantize_4bit and not _cuda():
        raise ConfigError("quantize_4bit needs a CUDA GPU (set dpo.quantize_4bit: false on CPU)")

    ckpt_dir = cfg.work_dir / "dpo" / "checkpoints"
    old = sorted(ckpt_dir.glob("checkpoint-*")) if ckpt_dir.is_dir() else []
    if old and not resume:
        raise RunStateError(f"checkpoints from an earlier run exist in {ckpt_dir}: use --resume to continue "
                            f"that run, or delete the folder to start over")

    pairs = build_pairs(cfg)
    if not pairs.pairs_train:
        raise EmptyStageError("no DPO pairs: no problem has both a passing and a failing answer "
                              f"(see {cfg.work_dir / 'dpo' / 'pairs_report.md'})")

    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(ckpt_dir)) if old else None
        log.info("resuming from %s", checkpoint) if checkpoint else log.info("no checkpoint found, starting fresh")

    out = cfg.work_dir / "dpo"
    val_path = out / "pairs_val.jsonl" if pairs.pairs_val else None
    trainer = build_dpo_trainer(cfg, out / "pairs_train.jsonl", val_path)
    result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = trainer.evaluate() if val_path else {}

    adapter = out / "adapter"
    trainer.save_model(str(adapter))
    report = DpoReport(pairs_train=pairs.pairs_train, pairs_val=pairs.pairs_val,
                       train_loss=_number(result.training_loss), eval_loss=_number(metrics.get("eval_loss")),
                       reward_accuracy=_number(metrics.get("eval_rewards/accuracies")), adapter=adapter)
    (out / "report.json").write_text(json.dumps({**asdict(report), "adapter": str(adapter)}, indent=2),
                                     encoding="utf-8")
    return report
