import json
import logging

import pytest

pytest.importorskip("trl")

from finetune.config import ConfigError, load_config  # noqa: E402
from finetune.data.pipeline import EmptyStageError  # noqa: E402
from finetune.sft import train  # noqa: E402

from .conftest import row  # noqa: E402

BN = "```python\nprint(1)\n```\nএই কোড এক প্রিন্ট করে।"


def data(write_rows, n_train=8, n_val=2):
    write_rows("data/sft.jsonl", [row(i, answer=BN if i % 2 else row(i)["messages"][-1]["content"])
                                  for i in range(n_train)])
    write_rows("data/val.jsonl", [row(100 + i) for i in range(n_val)])


def test_loss_only_on_answer(make_config, write_rows):
    write_rows_fixture = write_rows
    from finetune.sft.convert import write_rows
    cfg = load_config(make_config())
    src = write_rows_fixture("data/sft.jsonl", [row(0)])
    write_rows([src], cfg.work_dir / "rows.jsonl")
    trainer = train.build_trainer(cfg, cfg.work_dir / "rows.jsonl", None)
    first = trainer.train_dataset[0]
    answer_ids = [t for t in first["labels"] if t != -100]
    assert trainer.processing_class.decode(answer_ids) == row(0)["messages"][2]["content"] + "<|im_end|>\n"


def test_run_sft_writes_adapter_and_report(make_config, write_rows):
    data(write_rows)
    cfg = load_config(make_config())
    report = train.run_sft(cfg)
    adapter = cfg.work_dir / "sft" / "adapter"
    assert (adapter / "adapter_config.json").exists()
    assert (adapter / "adapter_model.safetensors").exists()
    saved = json.loads((cfg.work_dir / "sft" / "report.json").read_text())
    assert saved["train_rows"] == 8 and saved["val_rows"] == 2 and saved["skipped"] == 0
    assert saved["train_loss"] > 0 and saved["eval_loss"] is not None
    assert report.adapter == str(adapter)


def test_bangla_rows_are_added(make_config, write_rows):
    data(write_rows)
    write_rows("bangla/bangla.jsonl", [row(200 + i, answer=BN, suffix="#bn") for i in range(3)])
    assert train.run_sft(load_config(make_config())).train_rows == 11


def test_no_val_rows_trains_without_eval(make_config, write_rows):
    data(write_rows, n_val=0)
    report = train.run_sft(load_config(make_config()))
    assert report.val_rows == 0 and report.eval_loss is None


def test_missing_data_raises(make_config):
    with pytest.raises(EmptyStageError, match="run the data stage first"):
        train.run_sft(load_config(make_config()))


def test_all_rows_unusable_raises(make_config, write_rows):
    bad = row(0)
    bad["messages"] = bad["messages"][:2]
    write_rows("data/sft.jsonl", [bad, bad])
    with pytest.raises(EmptyStageError, match="2 skipped"):
        train.run_sft(load_config(make_config()))


def test_resume_without_checkpoint_starts_fresh(make_config, write_rows, caplog):
    data(write_rows)
    with caplog.at_level(logging.INFO, logger="finetune.sft"):
        train.run_sft(load_config(make_config()), resume=True)
    assert "no checkpoint found, starting fresh" in caplog.text


def test_resume_continues_from_checkpoint(make_config, write_rows, caplog, tmp_path):
    data(write_rows)
    first = load_config(make_config("sft: {max_steps: 2, save_steps: 2, eval_steps: 2, bf16: false, "
                                    "batch_size: 2, grad_accum: 1, max_length: 256, lora_r: 4, lora_alpha: 8}"))
    train.run_sft(first)
    second = load_config(make_config())  # max_steps: 3
    with caplog.at_level(logging.INFO, logger="finetune.sft"):
        train.run_sft(second, resume=True)
    assert "resuming from" in caplog.text and "checkpoint-2" in caplog.text
    state = json.loads((second.work_dir / "sft" / "checkpoints" / "checkpoint-3" / "trainer_state.json").read_text())
    assert state["global_step"] == 3


def test_4bit_without_cuda_fails_early(make_config, write_rows, monkeypatch):
    import torch
    data(write_rows)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def boom(cfg):
        raise AssertionError("load_base must not be called")
    monkeypatch.setattr(train, "load_base", boom)
    cfg = load_config(make_config("sft: {quantize_4bit: true}"))
    with pytest.raises(ConfigError, match="quantize_4bit needs a CUDA GPU"):
        train.run_sft(cfg)


# --- final review fixes ---

def test_fresh_run_refuses_old_checkpoints(make_config, write_rows):
    """I1: পুরনো রানের checkpoint থাকলে নতুন রান চুপচাপ শুরু হবে না (rotation সেগুলো মুছে ফেলত না)।"""
    data(write_rows)
    cfg = load_config(make_config())
    train.run_sft(cfg)
    with pytest.raises(train.RunStateError, match="--resume"):
        train.run_sft(cfg)


def test_rows_go_through_files(make_config, write_rows):
    """I5: সারিগুলো ফাইলে লেখা হয় আর সেখান থেকে (memory-mapped) পড়া হয়, সব RAM-এ list করে না।"""
    data(write_rows)
    cfg = load_config(make_config("sft: {num_proc: 1, max_steps: 1, bf16: false, batch_size: 2, "
                                  "grad_accum: 1, max_length: 256, lora_r: 4, lora_alpha: 8}"))
    train.run_sft(cfg)
    rows = (cfg.work_dir / "sft" / "train_rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 8 and json.loads(rows[0])["completion"][0]["role"] == "assistant"
    assert (cfg.work_dir / "sft" / "val_rows.jsonl").exists()
