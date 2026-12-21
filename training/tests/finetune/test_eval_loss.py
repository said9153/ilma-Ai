import json
import math

import pytest

pytest.importorskip("peft")

from finetune.config import load_config  # noqa: E402
from finetune.eval import loss  # noqa: E402

from .conftest import row  # noqa: E402


def val_row(i, language, user="What does this do?", answer="print('hello world')"):
    r = row(i, answer=answer, user=user, suffix=f"-{language}")
    r["language"] = language
    return r


def adapter(work, name="sft", seed=0):
    """নতুন LoRA adapter: B=0, তাই মডেল base-এর মতোই আচরণ করে।"""
    from peft import LoraConfig, get_peft_model

    from finetune.tiny_model import build_tiny
    model, _ = build_tiny(seed)
    path = work / name / "adapter"
    get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear")).save_pretrained(str(path))
    return path


@pytest.fixture
def setup(make_config, write_rows):
    def _setup(rows=None, extra="eval: {benchmarks: [], loss_batch_size: 2}"):
        cfg = load_config(make_config(extra))
        rows = rows if rows is not None else (
            [val_row(i, "python") for i in range(3)]
            + [val_row(i, "javascript", answer="function add(a, b) { return a + b; }") for i in range(2)])
        write_rows("data/val.jsonl", rows)
        return cfg
    return _setup


def test_losses_per_language(setup):
    cfg = setup()
    out = loss.language_losses(cfg, {})
    assert set(out) == {"base"}
    assert set(out["base"]) == {"python", "javascript"}
    assert out["base"]["python"][1] == 3 and out["base"]["javascript"][1] == 2
    for value, _ in out["base"].values():
        assert math.isfinite(value) and value > 0
    saved = json.loads((cfg.work_dir / "eval" / "loss.json").read_text())
    assert saved["base"]["python"] == [out["base"]["python"][0], 3]


def test_zero_adapter_equals_base(setup):
    cfg = setup()
    out = loss.language_losses(cfg, {"sft": adapter(cfg.work_dir), "dpo": None})
    assert set(out) == {"base", "sft"}  # adapter না থাকলে মডেলটা মাপা হয় না
    for lang in ("python", "javascript"):
        assert out["sft"][lang][0] == pytest.approx(out["base"][lang][0], abs=1e-5)
        assert out["sft"][lang][1] == out["base"][lang][1]


def test_prompt_tokens_not_counted(setup):
    cfg = setup([val_row(0, "python")])
    short = loss.scored_tokens(cfg, [val_row(0, "python")])
    longer = loss.scored_tokens(cfg, [val_row(0, "python", user="What does this long piece of code do here?")])
    assert short == longer > 0


def test_loss_max_rows(setup):
    rows = [val_row(i, "python") for i in range(5)]
    rows[0] = val_row(0, "python", answer="এই ফাংশন দুটো সংখ্যা যোগ করে।")  # প্রথম id-এর সারি আলাদা
    cfg = setup(rows, extra="eval: {benchmarks: [], loss_max_rows: 2, loss_batch_size: 1}")
    out = loss.language_losses(cfg, {})
    assert out["base"]["python"][1] == 2
    first_two = loss.language_losses(
        setup(rows[:2], extra="eval: {benchmarks: [], loss_batch_size: 1}"), {})
    assert out["base"]["python"][0] == pytest.approx(first_two["base"]["python"][0], abs=1e-6)
