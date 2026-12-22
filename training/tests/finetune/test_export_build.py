import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from finetune.config import load_config
from finetune.export import build
from finetune.export.build import CHATML, ExportError

LLAMA = "export: {llama_cpp_dir: %s, quant: %s}"


def fake_llama(tmp_path, quantize=True):
    d = tmp_path / "llama.cpp"
    (d / "build" / "bin").mkdir(parents=True)
    (d / "convert_hf_to_gguf.py").write_text("# fake")
    if quantize:
        (d / "build" / "bin" / "llama-quantize").write_text("#!/bin/sh\n")
    return d


class FakeRun:
    """argv লিখে রাখে, আর আসল প্রোগ্রামের মতো আউটপুট ফাইল বানায়।"""

    def __init__(self):
        self.calls = []

    def __call__(self, argv):
        argv = [str(a) for a in argv]
        self.calls.append(argv)
        if "--outfile" in argv:
            Path(argv[argv.index("--outfile") + 1]).write_bytes(b"GGUF-f16")
        elif argv[0].endswith("llama-quantize"):
            Path(argv[2]).write_bytes(b"GGUF-q")


def cfg_with(make_config, tmp_path, quant="Q8_0", llama=None):
    llama = llama or fake_llama(tmp_path)
    return load_config(make_config(LLAMA % (llama, quant)))


def test_gguf_name(make_config, tmp_path):
    cfg = load_config(make_config("export: {model_name: 'ilma-spark:1.0', quant: Q8_0}"))
    assert build.gguf_name(cfg) == "ilma-spark-1.0-q8_0.gguf"


def test_to_gguf_q8_direct(make_config, tmp_path):
    cfg = cfg_with(make_config, tmp_path)
    run = FakeRun()
    out = build.to_gguf(cfg, tmp_path / "merged", tmp_path / "out", run)
    assert out == tmp_path / "out" / build.gguf_name(cfg) and out.exists()
    assert len(run.calls) == 1
    argv = run.calls[0]
    assert argv[0] == sys.executable and argv[1].endswith("convert_hf_to_gguf.py")
    assert argv[argv.index("--outtype") + 1] == "q8_0"


def test_to_gguf_q4_quantizes_and_removes_f16(make_config, tmp_path):
    cfg = cfg_with(make_config, tmp_path, quant="Q4_K_M")
    run = FakeRun()
    out = build.to_gguf(cfg, tmp_path / "merged", tmp_path / "out", run)
    assert [c[0].rsplit("/", 1)[-1] for c in run.calls] == [Path(sys.executable).name, "llama-quantize"]
    assert run.calls[0][run.calls[0].index("--outtype") + 1] == "f16"
    assert run.calls[1][3] == "Q4_K_M" and out.read_bytes() == b"GGUF-q"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [out.name]  # F16 মুছে গেছে


def test_to_gguf_missing_output_errors(make_config, tmp_path):
    cfg = cfg_with(make_config, tmp_path)
    with pytest.raises(ExportError, match="no GGUF"):
        build.to_gguf(cfg, tmp_path / "merged", tmp_path / "out", lambda argv: None)


def test_llama_cpp_missing_errors(make_config, monkeypatch):
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    cfg = load_config(make_config())
    with pytest.raises(ExportError, match="export.llama_cpp_dir.*LLAMA_CPP_DIR"):
        build.llama_cpp(cfg)


def test_llama_cpp_from_env(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(fake_llama(tmp_path)))
    assert build.llama_cpp(load_config(make_config())) == tmp_path / "llama.cpp"


def test_quantize_binary_missing_errors(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    cfg = cfg_with(make_config, tmp_path, quant="Q4_K_M", llama=fake_llama(tmp_path, quantize=False))
    with pytest.raises(ExportError, match="cmake --build build --target llama-quantize"):
        build.to_gguf(cfg, tmp_path / "merged", tmp_path / "out", FakeRun())


def test_modelfile_template_and_stops(make_config, tmp_path):
    cfg = load_config(make_config("export: {model_name: 'ilma-spark:1.0', num_ctx: 8192, temperature: 0.3}"))
    gguf = tmp_path / "out" / "ilma-spark-1.0-q8_0.gguf"
    path = build.write_modelfile(cfg, gguf, tmp_path / "out")
    text = path.read_text()
    assert text.startswith("FROM ./ilma-spark-1.0-q8_0.gguf\n")
    assert f'TEMPLATE """{CHATML}"""' in text
    assert CHATML == ("{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
                      '{{ range .Messages }}{{ if ne .Role "system" }}'
                      "<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}{{ end }}<|im_start|>assistant\n")
    assert 'SYSTEM """You are Ilma."""' in text
    assert 'PARAMETER stop "<|im_end|>"' in text and 'PARAMETER stop "<|endoftext|>"' in text
    assert "PARAMETER num_ctx 8192" in text and "PARAMETER temperature 0.3" in text


def test_modelfile_refuses_triple_quote_in_system(make_config, tmp_path):
    cfg = load_config(make_config())
    import dataclasses
    bad = dataclasses.replace(cfg, system_prompt='Say """hi"""')
    with pytest.raises(ExportError, match='"""'):
        build.write_modelfile(bad, tmp_path / "m.gguf", tmp_path)


def fake_ollama(tmp_path, reply="def add(a, b): return a + b"):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "ollama"
    script.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/ollama.log\nif [ "$1" = run ]; then echo "{reply}"; fi\n')
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return bin_dir


def test_ollama_missing_returns_none(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    cfg = load_config(make_config())
    assert build.ollama_create(cfg, tmp_path / "Modelfile", FakeRun()) is None


@pytest.mark.skipif(os.name == "nt", reason="sh script")
def test_ollama_create_and_smoke(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(fake_ollama(tmp_path)) + os.pathsep + os.environ["PATH"])
    cfg = load_config(make_config("export: {model_name: 'ilma-spark:1.0'}"))
    reply = build.ollama_create(cfg, tmp_path / "Modelfile", build.default_run)
    assert reply == "def add(a, b): return a + b"
    log = (tmp_path / "ollama.log").read_text().splitlines()
    assert log[0] == f"create ilma-spark:1.0 -f {tmp_path / 'Modelfile'}"
    assert log[1].startswith("run ilma-spark:1.0 Write a Python function")


@pytest.mark.skipif(os.name == "nt", reason="sh script")
def test_ollama_empty_smoke_reply_errors(make_config, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(fake_ollama(tmp_path, reply="")) + os.pathsep + os.environ["PATH"])
    cfg = load_config(make_config())
    with pytest.raises(ExportError, match="empty"):
        build.ollama_create(cfg, tmp_path / "Modelfile", build.default_run)


def test_default_run_raises_on_failure():
    with pytest.raises(subprocess.CalledProcessError):
        build.default_run([sys.executable, "-c", "raise SystemExit(2)"])


def test_merge_tiny_matches_adapter_outputs(make_config, tmp_path):
    pytest.importorskip("peft")
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from finetune.tiny_model import build_tiny
    cfg = load_config(make_config())
    model, tok = build_tiny(cfg.eval.seed)
    torch.manual_seed(1)
    peft = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", init_lora_weights=False))
    adapter = tmp_path / "adapter"
    peft.save_pretrained(str(adapter))

    out = build.merge_adapter(cfg, adapter, tmp_path / "merged")
    assert (out / "config.json").exists() and (out / "tokenizer.json").exists()
    merged = AutoModelForCausalLM.from_pretrained(str(out))
    base, _ = build_tiny(cfg.eval.seed)
    expected = PeftModel.from_pretrained(base, str(adapter))
    ids = AutoTokenizer.from_pretrained(str(out))("def add(a, b):", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        a, b = merged(ids).logits, expected(ids).logits
    assert torch.allclose(a, b, atol=1e-4)
    with torch.no_grad():  # LoRA সত্যিই কিছু বদলেছে (B=0 হলে test অর্থহীন হতো)
        plain = build_tiny(cfg.eval.seed)[0](ids).logits
    assert not torch.allclose(a, plain, atol=1e-4)


def test_chatml_renders_system_once():
    # Ollama রাখে system message .System-এও আর .Messages-এও; loop-এ system বাদ না দিলে দুবার আসে
    assert '{{ range .Messages }}{{ if ne .Role "system" }}' in CHATML


def test_dockerfile_pins_and_checks_llama_cpp():
    text = (Path(build.__file__).parents[1] / "Dockerfile").read_text()
    assert "LLAMA_CPP_REF=master" not in text
    assert "convert_hf_to_gguf.py --help" in text and "test -x /opt/llama.cpp/build/bin/llama-quantize" in text
