"""YAML config পড়ে dataclass বানায়। সব সেটিং এখানে, যাতে Spark থেকে Flow-এ যেতে শুধু config বদলাতে হয়।"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Literal

import yaml

FORMATS = ("messages", "instruction", "commit", "text")  # text: শুধু প্রশ্ন, eval set-এর জন্য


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
class Config:
    name: str
    base_model: str
    work_dir: Path
    datasets: list[DatasetSpec]
    eval_sets: list[DatasetSpec]
    clean: CleanConfig
    mix: MixConfig
    system_prompt: str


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
    )
