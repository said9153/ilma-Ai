"""export-এর ধাপগুলো: adapter merge, llama.cpp দিয়ে GGUF, Ollama Modelfile, আর `ollama create`।

বাইরের প্রোগ্রাম (llama.cpp, ollama) Run দিয়ে চলে, যাতে test-এ সেগুলো ছাড়াই চলে।
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

from finetune.config import Config

Run = Callable[[list[str]], None]
Capture = Callable[[list[str]], str]

# Qwen-এর ChatML, ট্রেনিংয়ের chat template-এর মতোই; Ollama-র Go template ভাষায়।
# Ollama system message .System-এও রাখে, .Messages-এও; তাই loop-এ system বাদ, নইলে system prompt দুবার যায়।
CHATML = ("{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}"
          '{{ range .Messages }}{{ if ne .Role "system" }}'
          "<|im_start|>{{ .Role }}\n{{ .Content }}<|im_end|>\n{{ end }}{{ end }}<|im_start|>assistant\n")
_DIRECT = {"Q8_0": "q8_0", "F16": "f16", "BF16": "bf16"}  # convert script নিজেই এগুলো লেখে


class ExportError(Exception):
    """export চালানো গেল না (llama.cpp নেই, আউটপুট হয়নি ইত্যাদি); CLI exit 1।"""


def default_run(argv: list[str]) -> None:
    subprocess.run([str(a) for a in argv], check=True)


def default_capture(argv: list[str]) -> str:
    return subprocess.run([str(a) for a in argv], check=True, capture_output=True, text=True, timeout=600).stdout


def merge_adapter(cfg: Config, adapter: Path, out: Path) -> Path:
    """base (পূর্ণ precision, কখনো ৪-bit না) + adapter → একটা সাধারণ Hugging Face মডেল ফোল্ডার।"""
    from peft import PeftModel

    from finetune.sft.train import load_model

    model, tok = load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=False, seed=cfg.eval.seed)
    merged = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    return out


def gguf_name(cfg: Config) -> str:
    return f"{cfg.export.model_name.replace(':', '-')}-{cfg.export.quant.lower()}.gguf"


def llama_cpp(cfg: Config) -> Path:
    raw = cfg.export.llama_cpp_dir or os.getenv("LLAMA_CPP_DIR")
    if not raw:
        raise ExportError("llama.cpp not found: set export.llama_cpp_dir in the config or the LLAMA_CPP_DIR "
                          "environment variable (git clone https://github.com/ggml-org/llama.cpp)")
    path = Path(raw)
    if not (path / "convert_hf_to_gguf.py").exists():
        raise ExportError(f"{path} has no convert_hf_to_gguf.py: is export.llama_cpp_dir / LLAMA_CPP_DIR "
                          f"a llama.cpp checkout?")
    return path


def _quantize_bin(llama: Path) -> str:
    for p in (llama / "build" / "bin" / "llama-quantize", llama / "llama-quantize"):
        if p.exists():
            return str(p)
    found = shutil.which("llama-quantize")
    if found:
        return found
    raise ExportError(f"llama-quantize not found: build it in {llama} with "
                      f"`cmake -B build && cmake --build build --target llama-quantize -j`")


def to_gguf(cfg: Config, merged: Path, out_dir: Path, run: Run) -> Path:
    """merge করা ফোল্ডার → GGUF। Q8_0/F16/BF16 সরাসরি; বাকিগুলো আগে F16, তারপর llama-quantize।"""
    llama = llama_cpp(cfg)
    quant = cfg.export.quant
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / gguf_name(cfg)
    direct = quant in _DIRECT
    quantize = None if direct else _quantize_bin(llama)  # convert-এর আগেই, যাতে বড় কাজের পরে না থামে
    first = final if direct else out_dir / final.name.replace(f"-{quant.lower()}.gguf", "-f16.gguf")
    run([sys.executable, str(llama / "convert_hf_to_gguf.py"), str(merged), "--outfile", str(first),
         "--outtype", _DIRECT.get(quant, "f16")])
    if not first.exists():
        raise ExportError(f"convert_hf_to_gguf.py wrote no GGUF at {first}")
    if quantize:
        run([quantize, str(first), str(final), quant])
        if not final.exists():
            raise ExportError(f"llama-quantize wrote no GGUF at {final}")
        if not cfg.export.keep_merged:
            first.unlink()
    return final


def write_modelfile(cfg: Config, gguf: Path, out_dir: Path) -> Path:
    """Ollama Modelfile; FROM আপেক্ষিক, তাই ফোল্ডারটা যেমন আছে তেমন VPS-এ নেওয়া যায়।"""
    if '"""' in cfg.system_prompt:
        raise ExportError('system_prompt contains """, which cannot go inside a Modelfile SYSTEM block')
    x = cfg.export
    text = (f"FROM ./{Path(gguf).name}\n\n"
            f'TEMPLATE """{CHATML}"""\n\n'
            f'SYSTEM """{cfg.system_prompt}"""\n\n'
            'PARAMETER stop "<|im_end|>"\n'
            'PARAMETER stop "<|endoftext|>"\n'
            f"PARAMETER num_ctx {x.num_ctx}\n"
            f"PARAMETER temperature {x.temperature}\n")
    path = Path(out_dir) / "Modelfile"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def ollama_create(cfg: Config, modelfile: Path, run: Run, capture: Capture = default_capture) -> str | None:
    """ollama থাকলে মডেল বানিয়ে একটা ছোট প্রশ্ন করে দেখে; উত্তর ফেরত দেয়। ollama না থাকলে None।"""
    if shutil.which("ollama") is None:
        return None
    name = cfg.export.model_name
    run(["ollama", "create", name, "-f", str(modelfile)])
    if not cfg.export.smoke_prompt:
        return ""
    reply = capture(["ollama", "run", name, cfg.export.smoke_prompt]).strip()
    if not reply:
        raise ExportError(f"ollama run {name} gave an empty reply: the model or its template is broken")
    return reply
