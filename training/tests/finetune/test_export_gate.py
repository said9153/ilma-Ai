import json
from dataclasses import asdict

import pytest

from finetune.config import load_config
from finetune.eval.gate import GateResult
from finetune.eval.stage import fingerprint
from finetune.export.gate import GateError, allowed_model


def adapter(cfg, name="dpo"):
    path = cfg.work_dir / name / "adapter"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_bytes(b"weights")
    return path


def write_gate(cfg, passed=True, final="dpo", reasons=(), fp=None):
    path = cfg.work_dir / "eval" / "gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = fp if fp is not None else fingerprint(cfg, cfg.work_dir / final / "adapter")
    path.write_text(json.dumps(asdict(GateResult(passed, final, 40.0, 45.0, list(reasons), fingerprint=fp))))


@pytest.fixture
def cfg(make_config):
    return load_config(make_config())


def test_gate_missing_refuses(cfg):
    adapter(cfg)
    with pytest.raises(GateError, match="run the eval stage first"):
        allowed_model(cfg)


def test_gate_failed_refuses(cfg):
    adapter(cfg)
    write_gate(cfg, passed=False, reasons=["he/python: 40.0 vs base 45.0 (dropped 5.0 points, limit 2.0)"])
    with pytest.raises(GateError, match="the release gate failed: he/python"):
        allowed_model(cfg)


def test_gate_passed_allows(cfg):
    path = adapter(cfg)
    write_gate(cfg)
    assert allowed_model(cfg) == ("dpo", path)


def test_gate_fingerprint_mismatch_refuses(cfg):
    path = adapter(cfg)
    write_gate(cfg)
    (path / "adapter_model.safetensors").write_bytes(b"retrained after eval")
    with pytest.raises(GateError, match="dpo adapter changed since eval.*run the eval stage again"):
        allowed_model(cfg)


def test_gate_final_adapter_missing_refuses(cfg):
    write_gate(cfg, final="sft", fp="abc")
    with pytest.raises(GateError, match="sft adapter"):
        allowed_model(cfg)
