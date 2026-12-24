"""কয়েকটা test file-এ লাগে এমন helper: tmp ফোল্ডারে ছোট config আর নকল JSONL বানানো।"""

import textwrap
from pathlib import Path

import pytest

from finetune.data.schema import write_jsonl

CONFIG = """
name: t
base_model: tiny-random
work_dir: {work}
system_prompt: You are Ilma.
datasets: []
eval_sets: []
sft: {{lora_r: 4, lora_alpha: 8, batch_size: 2, grad_accum: 1, max_length: 256, max_steps: 3,
       eval_steps: 2, save_steps: 2, logging_steps: 1, bf16: false}}
{extra}
"""


def row(i, answer="```python\nprint(1)\n```\nThis prints one.", user="What does this do?", suffix=""):
    return {"id": f"s:train:{i}{suffix}", "source": "s", "language": "python",
            "messages": [{"role": "system", "content": "You are Ilma."},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": answer}]}


@pytest.fixture
def make_config(tmp_path):
    def _make(extra: str = "") -> Path:
        p = tmp_path / "c.yaml"
        p.write_text(textwrap.dedent(CONFIG.format(work=tmp_path / "work", extra=extra)), encoding="utf-8")
        return p
    return _make


@pytest.fixture
def write_rows(tmp_path):
    def _write(name: str, rows: list[dict]) -> Path:
        path = tmp_path / "work" / name
        write_jsonl(path, rows)
        return path
    return _write


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    # test-এ কখনো Hugging Face-এ যাওয়া হবে না
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
