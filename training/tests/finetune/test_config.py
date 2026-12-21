import textwrap

import pytest

from finetune.config import ConfigError, load_config

BASE = """
name: t
base_model: Qwen/x
work_dir: run
system_prompt: hi
datasets:
  - {name: a, hf_id: o/a, split: train, license: mit, format: %s}
eval_sets: []
%s
"""


def write(tmp_path, fmt="instruction", extra=""):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(BASE % (fmt, extra)), encoding="utf-8")
    return p


def test_load_tiny_config():
    cfg = load_config("finetune/configs/tiny.yaml")
    assert cfg.name == "tiny"
    assert len(cfg.datasets) >= 1
    assert cfg.mix.cap_share == 0.5
    assert cfg.work_dir.is_absolute()


def test_defaults_applied(tmp_path):
    cfg = load_config(write(tmp_path))
    assert cfg.clean.minhash_threshold == 0.85
    assert cfg.clean.contamination_ngram == 13
    assert cfg.work_dir == (tmp_path / "run").resolve()


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ConfigError, match="format"):
        load_config(write(tmp_path, fmt="csv"))


def test_bad_share_rejected(tmp_path):
    with pytest.raises(ConfigError, match="cap_share"):
        load_config(write(tmp_path, extra="mix: {cap_share: 1.5}"))


def test_missing_required_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nwork_dir: r\nsystem_prompt: s\ndatasets: []\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="base_model"):
        load_config(p)


def test_fields_must_be_mapping(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nbase_model: b\nwork_dir: r\nsystem_prompt: s\ndatasets:\n"
                 "  - {name: a, hf_id: o/a, split: train, license: mit, format: instruction, fields: q}\n",
                 encoding="utf-8")
    with pytest.raises(ConfigError, match="fields"):
        load_config(p)


def test_sft_and_bangla_default_when_missing(tmp_path):
    from finetune.config import BanglaConfig, TrainConfig
    cfg = load_config(write(tmp_path))
    assert cfg.sft == TrainConfig()
    assert cfg.bangla == BanglaConfig()
    assert cfg.sft.lora_r == 16 and cfg.sft.learning_rate == 2e-4 and cfg.sft.max_length == 4096
    assert cfg.bangla.share == 0.05 and cfg.bangla.model == "Qwen/Qwen2.5-Coder-32B-Instruct"


def test_sft_values_read_from_yaml(tmp_path):
    from finetune.config import TrainConfig
    cfg = load_config(write(tmp_path, extra="sft: {lora_r: 8, quantize_4bit: true, max_steps: 3}"))
    assert cfg.sft.lora_r == 8
    assert cfg.sft.quantize_4bit is True
    assert cfg.sft.max_steps == 3
    assert cfg.sft.lora_alpha == TrainConfig().lora_alpha


def test_sft_unknown_key_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"sft: unknown keys \['lr'\]"):
        load_config(write(tmp_path, extra="sft: {lr: 1}"))


@pytest.mark.parametrize("key,value", [
    ("lora_r", 0), ("learning_rate", 0), ("epochs", 0), ("batch_size", 0), ("max_length", 16),
])
def test_sft_invalid_values_rejected(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"sft.{key}"):
        load_config(write(tmp_path, extra=f"sft: {{{key}: {value}}}"))


def test_bangla_share_range(tmp_path):
    with pytest.raises(ConfigError, match="bangla.share"):
        load_config(write(tmp_path, extra="bangla: {share: 1.5}"))
    with pytest.raises(ConfigError, match="bangla.min_bangla_ratio"):
        load_config(write(tmp_path, extra="bangla: {min_bangla_ratio: -0.1}"))
    assert load_config(write(tmp_path, extra="bangla: {share: 0}")).bangla.share == 0


def test_sandbox_defaults(tmp_path):
    from finetune.config import SandboxConfig
    cfg = load_config(write(tmp_path))
    assert cfg.sandbox == SandboxConfig()
    assert cfg.sandbox.timeout_s == 10 and cfg.sandbox.backend == "docker"


@pytest.mark.parametrize("key,value", [
    ("backend", "podman"), ("timeout_s", 0), ("memory_mb", 32), ("workers", 0), ("output_chars", -1),
])
def test_sandbox_rejects_bad_values(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"sandbox.{key}"):
        load_config(write(tmp_path, extra=f"sandbox: {{{key}: {value}}}"))
