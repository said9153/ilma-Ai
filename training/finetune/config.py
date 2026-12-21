"""YAML config পড়ে dataclass বানায়। সব সেটিং এখানে, যাতে Spark থেকে Flow-এ যেতে শুধু config বদলাতে হয়।"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml

FORMATS = ("messages", "instruction", "commit", "text", "problem")  # text: শুধু প্রশ্ন, eval set-এর জন্য; problem: test-সহ সমস্যা


class ConfigError(ValueError):
    """config ফাইলে ভুল থাকলে।"""


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_id: str
    split: str | list[str]
    license: str
    format: Literal["messages", "instruction", "commit", "text"]
    fields: dict[str, str] = field(default_factory=dict)
    max_rows: int | None = None
    subsets: list[str] = field(default_factory=list)  # Hugging Face-এর config/subset নাম

    def splits(self) -> list[str]:
        return [self.split] if isinstance(self.split, str) else list(self.split)


@dataclass(frozen=True)
class CleanConfig:
    min_chars: int = 20
    max_chars: int = 20000
    minhash_threshold: float = 0.85
    minhash_perms: int = 128
    contamination_ngram: int = 13


@dataclass(frozen=True)
class MixConfig:
    cap_share: float = 0.25
    min_examples: int = 2000
    max_repeat: int = 3
    val_fraction: float = 0.01
    seed: int = 1234


@dataclass(frozen=True)
class TrainConfig:
    """SFT (LoRA) সেটিং। Flow-এ quantize_4bit: true দিলে QLoRA।"""
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: str | list[str] = "all-linear"
    learning_rate: float = 2e-4
    epochs: float = 2.0
    batch_size: int = 4
    grad_accum: int = 8
    max_length: int = 4096
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    eval_steps: int = 500
    save_steps: int = 500
    save_total_limit: int = 3
    bf16: bool = True
    quantize_4bit: bool = False
    max_steps: int = -1  # -1 মানে epochs অনুযায়ী
    num_proc: int = 0  # tokenize করার process; 0 মানে বড় ডেটায় CPU-র অর্ধেক, ছোট ডেটায় ১টা
    seed: int = 1234


@dataclass(frozen=True)
class BanglaConfig:
    """উত্তরের ব্যাখ্যা বাংলায় লেখানোর সেটিং (কোড অপরিবর্তিত)।"""
    share: float = 0.05
    model: str = "Qwen/Qwen2.5-Coder-32B-Instruct"
    min_bangla_ratio: float = 0.5
    max_tokens: int = 2048
    review_samples: int = 30
    chunk_size: int = 2000  # এতগুলো উদাহরণ শেষ হলেই ফাইলে লেখা হয়, crash হলেও হারায় না
    tensor_parallel_size: int = 1  # 32B মডেল কয়টা GPU-তে ভাগ করে চলবে
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.9
    seed: int = 1234


@dataclass(frozen=True)
class SandboxConfig:
    """কোড চালানোর sandbox। docker = আসল; local = শুধু test-এর জন্য (নিরাপদ না)।"""
    backend: Literal["docker", "local"] = "docker"
    registry: str = "docker.io/library"
    timeout_s: int = 10
    memory_mb: int = 512
    cpus: float = 1.0
    pids: int = 128
    tmpfs_mb: int = 256
    workers: int = 8
    output_chars: int = 2000


def _runner_languages() -> list[str]:
    from finetune.sandbox.runners import RUNNERS
    return [lang for lang in RUNNERS if lang != "python"]


@dataclass(frozen=True)
class ProblemsConfig:
    """test-সহ Python সমস্যা, আর বড় মডেল দিয়ে সেগুলো অন্য ভাষায় অনুবাদ (চালিয়ে যাচাই করে)।"""
    sets: list[DatasetSpec] = field(default_factory=list)
    languages: list[str] = field(default_factory=_runner_languages)
    per_language: int = 2000
    model: str = "Qwen/Qwen2.5-Coder-32B-Instruct"
    engine: Literal["vllm", "hf"] = "vllm"
    max_tokens: int = 2048
    tensor_parallel_size: int = 1
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.9
    chunk_size: int = 500
    seed: int = 1234


@dataclass(frozen=True)
class SampleConfig:
    """SFT মডেল দিয়ে প্রতিটা সমস্যার কয়েকটা উত্তর লেখানো।"""
    n: int = 8
    temperature: float = 0.8
    top_p: float = 0.95
    max_tokens: int = 1024
    engine: Literal["vllm", "hf"] = "vllm"
    adapter: str | None = None  # None মানে work_dir/sft/adapter
    max_problems: int | None = None
    chunk_size: int = 256
    tensor_parallel_size: int = 1
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    seed: int = 1234


@dataclass(frozen=True)
class DpoConfig:
    """pass/fail জোড়া দিয়ে DPO; SFT adapter-টাই আরও ট্রেন হয়।"""
    pairs_per_problem: int = 2
    val_fraction: float = 0.05
    beta: float = 0.1
    learning_rate: float = 5e-6
    epochs: float = 1.0
    batch_size: int = 2
    grad_accum: int = 8
    max_length: int = 2048
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    eval_steps: int = 200
    save_steps: int = 200
    save_total_limit: int = 2
    bf16: bool = True
    quantize_4bit: bool = False  # Flow (7B)-এর জন্য QLoRA
    max_steps: int = -1
    seed: int = 1234


@dataclass(frozen=True)
class Config:
    name: str
    base_model: str
    work_dir: Path
    datasets: list[DatasetSpec]
    eval_sets: list[DatasetSpec]
    clean: CleanConfig
    mix: MixConfig
    system_prompt: str
    sft: TrainConfig = field(default_factory=TrainConfig)
    bangla: BanglaConfig = field(default_factory=BanglaConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    problems: ProblemsConfig = field(default_factory=ProblemsConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)
    dpo: DpoConfig = field(default_factory=DpoConfig)


def _require(d: dict, key: str, where: str) -> Any:
    if key not in d or d[key] is None:
        raise ConfigError(f"{where}: missing required key '{key}'")
    return d[key]


def _sub(cls, raw: Any, where: str):
    raw = raw or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a mapping")
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ConfigError(f"{where}: unknown keys {sorted(unknown)}")
    return cls(**raw)


def _dataset(raw: Any, where: str) -> DatasetSpec:
    if not isinstance(raw, dict):
        raise ConfigError(f"{where} must be a mapping")
    for key in ("name", "hf_id", "split", "license", "format"):
        _require(raw, key, where)
    if raw["format"] not in FORMATS:
        raise ConfigError(f"{where}: format must be one of {FORMATS}, got '{raw['format']}'")
    if not isinstance(raw.get("fields", {}), dict):
        raise ConfigError(f"{where}: fields must be a mapping")
    if not isinstance(raw.get("subsets", []), list):
        raise ConfigError(f"{where}: subsets must be a list")
    split = raw["split"]
    if not (isinstance(split, str) or (isinstance(split, list) and split and all(isinstance(s, str) for s in split))):
        raise ConfigError(f"{where}: split must be a name or a list of names")
    if raw.get("max_rows") is not None and not isinstance(raw["max_rows"], int):
        raise ConfigError(f"{where}: max_rows must be an integer")
    return _sub(DatasetSpec, raw, where)


def _problems(raw: Any) -> ProblemsConfig:
    from finetune.data.languages import canonical
    from finetune.sandbox.runners import RUNNERS

    raw = dict(raw or {}) if isinstance(raw, dict) or raw is None else raw
    if not isinstance(raw, dict):
        raise ConfigError("problems must be a mapping")
    sets = []
    for i, d in enumerate(raw.pop("sets", None) or []):
        spec = _dataset(d, f"problems.sets[{i}]")
        if spec.format != "problem":
            raise ConfigError(f"problems.sets[{i}]: problem sets need format: problem, got '{spec.format}'")
        sets.append(spec)
    if "languages" in raw:
        langs = []
        for name in raw["languages"] or []:
            lang = canonical(str(name))
            if lang not in RUNNERS:
                raise ConfigError(f"problems.languages: no sandbox runner for '{name}'")
            if lang not in langs:
                langs.append(lang)
        raw["languages"] = langs
    cfg = _sub(ProblemsConfig, {**raw, "sets": sets}, "problems")
    if cfg.engine not in ("vllm", "hf"):
        raise ConfigError(f"problems.engine must be 'vllm' or 'hf', got '{cfg.engine}'")
    for key in ("per_language", "chunk_size", "max_tokens", "tensor_parallel_size"):
        if getattr(cfg, key) < 1:
            raise ConfigError(f"problems.{key} must be >= 1, got {getattr(cfg, key)}")
    if cfg.max_model_len < 256 or not 0 < cfg.gpu_memory_utilization <= 1:
        raise ConfigError("problems.max_model_len must be >= 256 and problems.gpu_memory_utilization in (0, 1]")
    return cfg


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read config {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError("config must be a mapping")

    for key in ("name", "base_model", "work_dir", "system_prompt"):
        _require(raw, key, "config")

    mix = _sub(MixConfig, raw.get("mix"), "mix")
    if not 0 < mix.cap_share <= 1:
        raise ConfigError(f"mix.cap_share must be in (0, 1], got {mix.cap_share}")
    if not 0 <= mix.val_fraction < 1:
        raise ConfigError(f"mix.val_fraction must be in [0, 1), got {mix.val_fraction}")
    if mix.max_repeat < 1 or mix.min_examples < 0:
        raise ConfigError("mix.max_repeat must be >= 1 and mix.min_examples >= 0")

    clean = _sub(CleanConfig, raw.get("clean"), "clean")
    if not 0 < clean.minhash_threshold <= 1:
        raise ConfigError("clean.minhash_threshold must be in (0, 1]")

    sft = _sub(TrainConfig, raw.get("sft"), "sft")
    for key in ("lora_r", "lora_alpha", "batch_size", "grad_accum", "logging_steps",
                "eval_steps", "save_steps", "save_total_limit"):
        if getattr(sft, key) < 1:
            raise ConfigError(f"sft.{key} must be >= 1, got {getattr(sft, key)}")
    for key in ("learning_rate", "epochs"):
        if getattr(sft, key) <= 0:
            raise ConfigError(f"sft.{key} must be > 0, got {getattr(sft, key)}")
    if sft.num_proc < 0:
        raise ConfigError(f"sft.num_proc must be >= 0, got {sft.num_proc}")
    if sft.max_length < 64:
        raise ConfigError(f"sft.max_length must be >= 64, got {sft.max_length}")
    if not 0 <= sft.lora_dropout < 1 or not 0 <= sft.warmup_ratio < 1:
        raise ConfigError("sft.lora_dropout and sft.warmup_ratio must be in [0, 1)")

    bangla = _sub(BanglaConfig, raw.get("bangla"), "bangla")
    if not 0 <= bangla.share <= 1:
        raise ConfigError(f"bangla.share must be in [0, 1], got {bangla.share}")
    if not 0 <= bangla.min_bangla_ratio <= 1:
        raise ConfigError(f"bangla.min_bangla_ratio must be in [0, 1], got {bangla.min_bangla_ratio}")
    if bangla.max_tokens < 1 or bangla.review_samples < 0:
        raise ConfigError("bangla.max_tokens must be >= 1 and bangla.review_samples >= 0")
    if bangla.chunk_size < 1 or bangla.tensor_parallel_size < 1 or bangla.max_model_len < 256:
        raise ConfigError("bangla.chunk_size and tensor_parallel_size must be >= 1, max_model_len >= 256")
    if not 0 < bangla.gpu_memory_utilization <= 1:
        raise ConfigError("bangla.gpu_memory_utilization must be in (0, 1]")

    sandbox = _sub(SandboxConfig, raw.get("sandbox"), "sandbox")
    if sandbox.backend not in ("docker", "local"):
        raise ConfigError(f"sandbox.backend must be 'docker' or 'local', got '{sandbox.backend}'")
    for key, low in (("timeout_s", 1), ("pids", 1), ("workers", 1), ("memory_mb", 64), ("tmpfs_mb", 16),
                     ("output_chars", 0)):
        if getattr(sandbox, key) < low:
            raise ConfigError(f"sandbox.{key} must be >= {low}, got {getattr(sandbox, key)}")
    if sandbox.cpus <= 0:
        raise ConfigError(f"sandbox.cpus must be > 0, got {sandbox.cpus}")

    problems = _problems(raw.get("problems"))

    sample = _sub(SampleConfig, raw.get("sample"), "sample")
    if sample.n < 2:
        raise ConfigError(f"sample.n must be >= 2 (a pair needs two answers), got {sample.n}")
    if sample.engine not in ("vllm", "hf"):
        raise ConfigError(f"sample.engine must be 'vllm' or 'hf', got '{sample.engine}'")
    for key in ("max_tokens", "chunk_size", "tensor_parallel_size"):
        if getattr(sample, key) < 1:
            raise ConfigError(f"sample.{key} must be >= 1, got {getattr(sample, key)}")
    if sample.max_problems is not None and sample.max_problems < 1:
        raise ConfigError(f"sample.max_problems must be >= 1, got {sample.max_problems}")
    if sample.temperature < 0:
        raise ConfigError(f"sample.temperature must be >= 0, got {sample.temperature}")
    if not 0 < sample.top_p <= 1:
        raise ConfigError(f"sample.top_p must be in (0, 1], got {sample.top_p}")
    if sample.max_model_len < 256 or not 0 < sample.gpu_memory_utilization <= 1:
        raise ConfigError("sample.max_model_len must be >= 256 and sample.gpu_memory_utilization in (0, 1]")

    dpo = _sub(DpoConfig, raw.get("dpo"), "dpo")
    for key in ("pairs_per_problem", "batch_size", "grad_accum", "logging_steps", "eval_steps", "save_steps",
                "save_total_limit"):
        if getattr(dpo, key) < 1:
            raise ConfigError(f"dpo.{key} must be >= 1, got {getattr(dpo, key)}")
    for key in ("beta", "learning_rate", "epochs"):
        if getattr(dpo, key) <= 0:
            raise ConfigError(f"dpo.{key} must be > 0, got {getattr(dpo, key)}")
    if dpo.max_length < 64:
        raise ConfigError(f"dpo.max_length must be >= 64, got {dpo.max_length}")
    if not 0 <= dpo.val_fraction < 1:
        raise ConfigError(f"dpo.val_fraction must be in [0, 1), got {dpo.val_fraction}")
    if not 0 <= dpo.warmup_ratio < 1:
        raise ConfigError(f"dpo.warmup_ratio must be in [0, 1), got {dpo.warmup_ratio}")

    work_dir = Path(raw["work_dir"])
    if not work_dir.is_absolute():
        work_dir = (path.parent / work_dir).resolve()

    return Config(
        name=str(raw["name"]),
        base_model=str(raw["base_model"]),
        work_dir=work_dir,
        datasets=[_dataset(d, f"datasets[{i}]") for i, d in enumerate(raw.get("datasets") or [])],
        eval_sets=[_dataset(d, f"eval_sets[{i}]") for i, d in enumerate(raw.get("eval_sets") or [])],
        clean=clean,
        mix=mix,
        system_prompt=str(raw["system_prompt"]),
        sft=sft,
        bangla=bangla,
        sandbox=sandbox,
        problems=problems,
        sample=sample,
        dpo=dpo,
    )
