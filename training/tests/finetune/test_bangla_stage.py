import json

import pytest

from finetune.bangla.stage import REWRITE_PROMPT, run_bangla
from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import read_jsonl

from .conftest import row

CODE = "```python\nprint(1)\n```"
BN = f"{CODE}\nএই কোড এক প্রিন্ট করে, খুব সহজ একটা উদাহরণ।"


class Fake:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def __call__(self, prompts):
        self.prompts += prompts
        return [self.reply(p) if callable(self.reply) else self.reply for p in prompts]


def setup(make_config, write_rows, rows, share=1.0):
    write_rows("data/sft.jsonl", rows)
    return load_config(make_config(f"bangla: {{share: {share}, review_samples: 5}}"))


def out(cfg):
    return list(read_jsonl(cfg.work_dir / "bangla" / "bangla.jsonl"))


def test_keeps_good_rewrite(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(BN))
    assert report.selected == 1 and report.kept == 1
    [r] = out(cfg)
    assert r["id"] == "s:train:0#bn" and r["source"] == "s+bangla" and r["language"] == "python"
    assert r["messages"][-1]["content"] == BN
    assert r["messages"][:2] == row(0)["messages"][:2]


def test_rejects_changed_code(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(BN.replace("print(1)", "print(2)")))
    assert report.code_changed == 1 and report.kept == 0 and out(cfg) == []


def test_rejects_english_rewrite(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(f"{CODE}\nThis prints the number one."))
    assert report.not_bangla == 1 and out(cfg) == []


def test_rejects_empty_output(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    assert run_bangla(cfg, Fake("  ")).empty == 1


def test_skips_rows_already_bangla_and_repeats(make_config, write_rows):
    rows = [row(0), row(1, answer=BN), row(0, suffix="#r2"), row(2, answer=CODE)]
    cfg = setup(make_config, write_rows, rows)
    fake = Fake(BN)
    report = run_bangla(cfg, fake)
    assert report.selected == 1 and len(fake.prompts) == 1
    assert "This prints one." in fake.prompts[0]


def test_share_zero_writes_empty_file(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)], share=0)
    fake = Fake(BN)
    run_bangla(cfg, fake)
    assert fake.prompts == [] and out(cfg) == []


def test_selection_is_seeded_share(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(i) for i in range(10)], share=0.3)
    a, b = Fake(BN), Fake(BN)
    run_bangla(cfg, a)
    run_bangla(cfg, b)
    assert len(a.prompts) == 3 and a.prompts == b.prompts


def test_prompt_contains_answer_and_rule(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    fake = Fake(BN)
    run_bangla(cfg, fake)
    assert fake.prompts[0].startswith(REWRITE_PROMPT)
    assert "ANSWER:\n" + row(0)["messages"][-1]["content"] in fake.prompts[0]
    assert "exactly as is" in fake.prompts[0]


def test_missing_sft_jsonl_raises(make_config):
    cfg = load_config(make_config())
    with pytest.raises(EmptyStageError, match="run the data stage first"):
        run_bangla(cfg, Fake(BN))


def test_review_md_written(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(i) for i in range(8)])
    run_bangla(cfg, Fake(BN))
    text = (cfg.work_dir / "bangla" / "review.md").read_text(encoding="utf-8")
    assert 1 <= text.count("### ") <= 5
    assert "This prints one." in text and "এই কোড" in text
    report = json.loads((cfg.work_dir / "bangla" / "report.json").read_text())
    assert report["kept"] == 8
