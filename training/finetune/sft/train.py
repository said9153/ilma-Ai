"""`sft` ধাপ: LoRA দিয়ে instruction training, loss শুধু উত্তরে।

পড়ে: work_dir/data/sft.jsonl, data/val.jsonl, আর থাকলে bangla/bangla.jsonl
লেখে: work_dir/sft/adapter/ (LoRA adapter + tokenizer), sft/checkpoints/, sft/report.json,
      আর sft/train_rows.jsonl, val_rows.jsonl (TRL-এর রূপে; ফাইল থেকে পড়লে RAM কম লাগে আর
      tokenize করা অংশ cache হয়, তাই --resume-এ আবার tokenize করতে হয় না)
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from finetune.config import Config, ConfigError
from finetune.data.pipeline import EmptyStageError
from finetune.sft.convert import write_rows
from finetune.tiny_model import TINY, build_tiny

log = logging.getLogger("finetune.sft")

# এর চেয়ে কম সারিতে একাধিক process চালানোর খরচ লাভের চেয়ে বেশি
_PARALLEL_FROM = 10_000


class RunStateError(RuntimeError):
    """আগের রানের checkpoint থাকা অবস্থায় --resume ছাড়া নতুন রান।"""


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
    """(model, tokenizer) SFT-এর setting দিয়ে।"""
    return load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=cfg.sft.quantize_4bit, seed=cfg.sft.seed)


def load_model(base_model: str, *, bf16: bool, quantize_4bit: bool, seed: int):
    """(model, tokenizer)। tiny-random হলে ছোট random মডেল, না হলে Hugging Face থেকে।"""
    if base_model == TINY:
        return build_tiny(seed)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    token = os.getenv("HF_TOKEN")  # শুধু environment থেকে, কখনো ফাইলে না
    tok = AutoTokenizer.from_pretrained(base_model, token=token)
    kwargs = {"token": token, "dtype": torch.bfloat16 if bf16 and _cuda() else torch.float32}
    if quantize_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base_model, **kwargs)
    if quantize_4bit:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model)
    return model, tok


def _num_proc(cfg: Config, rows: int) -> int | None:
    """None মানে মূল process-এই; datasets 1 দিলেও আলাদা process খোলে, তাই 1-কে None করা হয়।"""
    n = cfg.sft.num_proc or ((os.cpu_count() or 2) // 2 if rows >= _PARALLEL_FROM else 1)
    return n if n > 1 else None


def build_trainer(cfg: Config, train_path: Path, val_path: Path | None, train_rows: int = 0):
    """train_path/val_path: prompt/completion সারির JSONL (write_rows-এর আউটপুট)।"""
    from datasets import load_dataset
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
        bf16=s.bf16 and cuda, fp16=s.fp16 and cuda, use_cpu=not cuda, activation_checkpointing=cuda,
        eval_strategy="steps" if val_path else "no", eval_steps=s.eval_steps,
        dataset_num_proc=_num_proc(cfg, train_rows),
        save_strategy="steps", save_steps=s.save_steps, save_total_limit=s.save_total_limit,
        report_to="none", seed=s.seed,
    )
    lora = LoraConfig(r=s.lora_r, lora_alpha=s.lora_alpha, lora_dropout=s.lora_dropout,
                      target_modules=s.target_modules, task_type="CAUSAL_LM")
    def load(path: Path):
        return load_dataset("json", data_files=str(path), split="train")
    return SFTTrainer(model=model, args=args, processing_class=tok, peft_config=lora,
                      train_dataset=load(train_path), eval_dataset=load(val_path) if val_path else None)


def run_sft(cfg: Config, resume: bool = False) -> SftReport:
    data = cfg.work_dir / "data"
    if not (data / "sft.jsonl").exists():
        raise EmptyStageError(f"run the data stage first: {data / 'sft.jsonl'} not found")
    if cfg.sft.quantize_4bit and not _cuda():
        raise ConfigError("quantize_4bit needs a CUDA GPU (set sft.quantize_4bit: false on CPU)")

    ckpt_dir = cfg.work_dir / "sft" / "checkpoints"
    old = sorted(ckpt_dir.glob("checkpoint-*")) if ckpt_dir.is_dir() else []
    if old and not resume:
        # না থামালে নতুন রানের ছোট নম্বরের checkpoint rotation-এ মুছে যায়, আর পরে --resume পুরনো রান চালায়
        raise RunStateError(f"checkpoints from an earlier run exist in {ckpt_dir}: use --resume to continue "
                            f"that run, or delete the folder to start over")

    out = cfg.work_dir / "sft"
    train_rows, skipped = write_rows([data / "sft.jsonl", cfg.work_dir / "bangla" / "bangla.jsonl"],
                                     out / "train_rows.jsonl")
    val_rows, val_skipped = write_rows([data / "val.jsonl"], out / "val_rows.jsonl")
    skipped += val_skipped
    if not train_rows:
        raise EmptyStageError(f"no usable training rows ({skipped} skipped)")

    checkpoint = None
    if resume:
        from transformers.trainer_utils import get_last_checkpoint
        checkpoint = get_last_checkpoint(str(ckpt_dir)) if old else None
        if checkpoint:
            log.info("resuming from %s", checkpoint)
        else:
            log.info("no checkpoint found, starting fresh")

    trainer = build_trainer(cfg, out / "train_rows.jsonl", out / "val_rows.jsonl" if val_rows else None,
                            train_rows=train_rows)
    result = trainer.train(resume_from_checkpoint=checkpoint)
    eval_loss = trainer.evaluate()["eval_loss"] if val_rows else None

    adapter = cfg.work_dir / "sft" / "adapter"
    trainer.save_model(str(adapter))
    report = SftReport(train_rows=train_rows, val_rows=val_rows, skipped=skipped,
                       train_loss=float(result.training_loss),
                       eval_loss=None if eval_loss is None or math.isnan(eval_loss) else float(eval_loss),
                       adapter=str(adapter))
    (cfg.work_dir / "sft" / "report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    return report
