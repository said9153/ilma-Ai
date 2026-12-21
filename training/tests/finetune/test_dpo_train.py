import json

import pytest

pytest.importorskip("trl")

from finetune.config import load_config  # noqa: E402
from finetune.data.pipeline import EmptyStageError  # noqa: E402
from finetune.dpo import train  # noqa: E402
from finetune.sft.train import RunStateError  # noqa: E402

from .test_pairs import make  # noqa: E402

DPO = "dpo: {max_steps: 2, bf16: false, batch_size: 1, grad_accum: 1, max_length: 128, val_fraction: 0, " \
      "learning_rate: 0.001, logging_steps: 1, save_steps: 1, eval_steps: 1}"


def sft_adapter(work):
    from peft import LoraConfig, get_peft_model

    from finetune.tiny_model import build_tiny
    model, _ = build_tiny(0)
    path = work / "sft" / "adapter"
    get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear")).save_pretrained(str(path))
    return path


def answers(n=3):
    return {f"p{i}:python": [(f"def f():\n    return {i}", "pass"), (f"def f():\n    return -{i}", "fail")]
            for i in range(n)}


@pytest.fixture
def ready(make_config):
    def _ready(extra=DPO):
        cfg = load_config(make_config(extra))
        sft_adapter(cfg.work_dir)
        make(cfg, answers())
        return cfg
    return _ready


def lora_weights(path):
    from safetensors.torch import load_file
    return load_file(str(path / "adapter_model.safetensors"))


def test_dpo_trains_on_tiny(ready):
    cfg = ready()
    report = train.run_dpo(cfg)
    adapter = cfg.work_dir / "dpo" / "adapter"
    assert (adapter / "adapter_config.json").exists()
    saved = json.loads((cfg.work_dir / "dpo" / "report.json").read_text())
    assert saved["pairs_train"] >= 1 and saved["train_loss"] is not None
    assert report.adapter == adapter


def test_dpo_adapter_differs_from_sft(ready):
    import torch
    cfg = ready()
    train.run_dpo(cfg)
    before = lora_weights(cfg.work_dir / "sft" / "adapter")
    after = lora_weights(cfg.work_dir / "dpo" / "adapter")
    assert before.keys() == after.keys()
    assert any(not torch.equal(before[k], after[k]) for k in before)


def test_dpo_reference_is_frozen_copy(ready, monkeypatch):
    import torch
    from peft.utils import get_peft_model_state_dict
    cfg = ready()
    seen = {}
    real = train.build_dpo_trainer

    def spy(*args, **kwargs):
        seen["trainer"] = real(*args, **kwargs)
        return seen["trainer"]
    monkeypatch.setattr(train, "build_dpo_trainer", spy)
    train.run_dpo(cfg)
    model = seen["trainer"].model
    assert "ref" in model.peft_config
    ref = get_peft_model_state_dict(model, adapter_name="ref")
    sft = lora_weights(cfg.work_dir / "sft" / "adapter")
    assert ref.keys() == sft.keys()
    assert all(torch.equal(ref[k].cpu(), sft[k]) for k in sft)


def test_dpo_requires_sft_adapter(make_config):
    cfg = load_config(make_config(DPO))
    make(cfg, answers())
    with pytest.raises(EmptyStageError, match="run the sft stage first"):
        train.run_dpo(cfg)


def test_dpo_old_checkpoints_need_resume(ready):
    cfg = ready()
    (cfg.work_dir / "dpo" / "checkpoints" / "checkpoint-1").mkdir(parents=True)
    with pytest.raises(RunStateError, match="--resume"):
        train.run_dpo(cfg)


def test_dpo_resume_continues(ready, make_config):
    cfg = ready()
    train.run_dpo(cfg)
    ckpts = sorted((cfg.work_dir / "dpo" / "checkpoints").glob("checkpoint-*"))
    assert ckpts
    longer = load_config(make_config(DPO.replace("max_steps: 2", "max_steps: 3")))
    train.run_dpo(longer, resume=True)
    state = json.loads((cfg.work_dir / "dpo" / "checkpoints" / "checkpoint-3" / "trainer_state.json").read_text())
    assert state["global_step"] == 3
