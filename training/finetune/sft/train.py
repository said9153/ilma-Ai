"""`sft` ধাপ: LoRA দিয়ে instruction training, loss শুধু উত্তরে।

পড়ে: work_dir/data/sft.jsonl, data/val.jsonl, আর থাকলে bangla/bangla.jsonl
লেখে: work_dir/sft/adapter/ (LoRA adapter + tokenizer), sft/checkpoints/, sft/report.json
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass

from finetune.config import Config, ConfigError
from finetune.data.pipeline import EmptyStageError
from finetune.sft.convert import load_rows
from finetune.tiny_model import TINY, build_tiny

log = logging.getLogger("finetune.sft")


@dataclass
class SftReport:
    train_rows: int
    val_rows: int
    skipped: int
    train_loss: float
    eval_loss: float | None
    adapter: str


def _cuda() -> bool:
    import torch
    return torch.cuda.is_available()


def load_base(cfg: Config):
    """(model, tokenizer)। tiny-random হলে ছোট random মডেল, না হলে Hugging Face থেকে।"""
    if cfg.base_model == TINY:
        return build_tiny(cfg.sft.seed)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.getenv("HF_TOKEN")  # শুধু environment থেকে, কখনো ফাইলে না
    tok = AutoTokenizer.from_pretrained(cfg.base_model, token=token)
    kwargs = {"token": token, "dtype": torch.bfloat16 if cfg.sft.bf16 and _cuda() else torch.float32}
    if cfg.sft.quantize_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **kwargs)
    if cfg.sft.quantize_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    return model, tok


def build_trainer(cfg: Config, train_rows: list[dict], val_rows: list[dict]):
    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    s, cuda = cfg.sft, _cuda()
    model, tok = load_base(cfg)
    args = SFTConfig(
        output_dir=str(cfg.work_dir / "sft" / "checkpoints"),
        num_train_epochs=s.epochs, max_steps=s.max_steps,
        per_device_train_batch_size=s.batch_size, per_device_eval_batch_size=s.batch_size,
        gradient_accumulation_steps=s.grad_accum,
        # transformers 5-এ warmup_ratio নেই; [0, 1) float দিলে warmup_steps সেটাকে অনুপাত ধরে
        learning_rate=s.learning_rate, warmup_steps=float(s.warmup_ratio), lr_scheduler_type="cosine",
        logging_steps=s.logging_steps, max_length=s.max_length, packing=False,
        completion_only_loss=True,
        bf16=s.bf16 and cuda, use_cpu=not cuda, activation_checkpointing=cuda,
        eval_strategy="steps" if val_rows else "no", eval_steps=s.eval_steps,
        save_strategy="steps", save_steps=s.save_steps, save_total_limit=s.save_total_limit,
        report_to="none", seed=s.seed,
    )
    lora = LoraConfig(r=s.lora_r, lora_alpha=s.lora_alpha, lora_dropout=s.lora_dropout,
                      target_modules=s.target_modules, task_type="CAUSAL_LM")
    return SFTTrainer(model=model, args=args, processing_class=tok, peft_config=lora,
                      train_dataset=Dataset.from_list(train_rows),
                      eval_dataset=Dataset.from_list(val_rows) if val_rows else None)


def run_sft(cfg: Config, resume: bool = False) -> SftReport:
    data = cfg.work_dir / "data"
    if not (data / "sft.jsonl").exists():
        raise EmptyStageError(f"run the data stage first: {data / 'sft.jsonl'} not found")
    if cfg.sft.quantize_4bit and not _cuda():
        raise ConfigError("quantize_4bit needs a CUDA GPU (set sft.quantize_4bit: false on CPU)")

    train_rows, skipped = load_rows([data / "sft.jsonl", cfg.work_dir / "bangla" / "bangla.jsonl"])
    val_rows, val_skipped = load_rows([data / "val.jsonl"])
    skipped += val_skipped
    if not train_rows:
        raise EmptyStageError(f"no usable training rows ({skipped} skipped)")

    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint
        ckpt_dir = cfg.work_dir / "sft" / "checkpoints"
        checkpoint = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
        if checkpoint:
            log.info("resuming from %s", checkpoint)
        else:
            log.info("no checkpoint found, starting fresh")

    trainer = build_trainer(cfg, train_rows, val_rows)
    result = trainer.train(resume_from_checkpoint=checkpoint)
    eval_loss = trainer.evaluate()["eval_loss"] if val_rows else None

    adapter = cfg.work_dir / "sft" / "adapter"
    trainer.save_model(str(adapter))
    report = SftReport(train_rows=len(train_rows), val_rows=len(val_rows), skipped=skipped,
                       train_loss=float(result.training_loss),
                       eval_loss=None if eval_loss is None or math.isnan(eval_loss) else float(eval_loss),
                       adapter=str(adapter))
    (cfg.work_dir / "sft" / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report
