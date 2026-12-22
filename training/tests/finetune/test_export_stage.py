import json

import pytest

pytest.importorskip("peft")

from finetune.config import load_config  # noqa: E402
from finetune.export.gate import GateError  # noqa: E402
from finetune.export.stage import run_export  # noqa: E402

from .test_export_build import FakeRun, fake_llama  # noqa: E402
from .test_export_gate import write_gate  # noqa: E402


def tiny_adapter(cfg, name="dpo", seed=1):
    import torch
    from peft import LoraConfig, get_peft_model

    from finetune.tiny_model import build_tiny
    model, _ = build_tiny(cfg.eval.seed)
    torch.manual_seed(seed)
    path = cfg.work_dir / name / "adapter"
    get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear",
                                     init_lora_weights=False)).save_pretrained(str(path))
    return path


@pytest.fixture
def ready(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "no-ollama"))  # ollama নেই: GGUF আর Modelfile তবু হয়
    cfg = load_config(make_config(f"export: {{llama_cpp_dir: {fake_llama(tmp_path)}, model_name: 'ilma-t:1.0'}}"))
    tiny_adapter(cfg)
    write_gate(cfg)
    return cfg


def test_export_runs_all_steps(ready):
    run = FakeRun()
    report = run_export(ready, run)
    out = ready.work_dir / "export"
    assert report.gguf == out / "ilma-t-1.0-q8_0.gguf" and report.gguf.exists()
    assert report.final_model == "dpo" and report.created is False and report.smoke_reply is None
    assert report.size_bytes == len(b"GGUF-f16") and len(report.sha256) == 64
    assert (out / "Modelfile").read_text().startswith("FROM ./ilma-t-1.0-q8_0.gguf")
    assert not (out / "merged").exists()  # keep_merged: false
    saved = json.loads((out / "export.json").read_text())
    assert saved["sha256"] == report.sha256 and saved["model_name"] == "ilma-t:1.0"
    md = (out / "report.md").read_text()
    assert "docker compose cp" in md and "SPARK_BASE=ilma-t:1.0" in md
    assert "docker compose exec ollama ollama create ilma-t:1.0 -f /tmp/ilma/Modelfile" in md
    merged_arg = run.calls[0][2]
    assert merged_arg.endswith("merged")


def test_resume_skips_done_steps(ready):
    run_export(ready, FakeRun())
    again = FakeRun()
    report = run_export(ready, again)
    assert again.calls == [] and report.gguf.exists()


def test_new_fingerprint_starts_clean(ready):
    run_export(ready, FakeRun())
    tiny_adapter(ready, seed=2)  # আবার train করা
    with pytest.raises(GateError, match="run the eval stage again"):
        run_export(ready, FakeRun())
    write_gate(ready)  # নতুন eval
    marker = ready.work_dir / "export" / "old.txt"
    marker.write_text("from the old model")
    run = FakeRun()
    run_export(ready, run)
    assert len(run.calls) == 1 and not marker.exists()


def test_new_quant_starts_clean(ready, tmp_path):
    import dataclasses
    run_export(ready, FakeRun())
    q4 = dataclasses.replace(ready, export=dataclasses.replace(ready.export, quant="Q4_K_M"))
    run = FakeRun()
    report = run_export(q4, run)
    assert len(run.calls) == 2 and report.gguf.name == "ilma-t-1.0-q4_k_m.gguf"
    assert not (ready.work_dir / "export" / "ilma-t-1.0-q8_0.gguf").exists()


def test_export_refuses_failed_gate(ready):
    write_gate(ready, passed=False, reasons=["average 40.0 vs base 45.0"])
    run = FakeRun()
    with pytest.raises(GateError, match="release gate failed"):
        run_export(ready, run)
    assert run.calls == [] and not (ready.work_dir / "export" / "merged").exists()
