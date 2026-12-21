import json

import pytest

from finetune.bangla.stage import QUESTION_PROMPT, REWRITE_PROMPT, run_bangla
from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import read_jsonl

from .conftest import row

CODE = "```python\nprint(1)\n```"
BN = f"{CODE}\nএই কোড এক প্রিন্ট করে, খুব সহজ একটা উদাহরণ।"


def both(prompt):
    """প্রশ্নের prompt-এ বাংলা প্রশ্ন, উত্তরের prompt-এ বাংলা উত্তর।"""
    return BN_Q if "QUESTION:\n" in prompt else BN


BN_Q = "এই কোড কী করে?"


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
    report = run_bangla(cfg, Fake(both))
    assert report.selected == 1 and report.kept == 1
    [r] = out(cfg)
    assert r["id"] == "s:train:0#bn" and r["source"] == "s+bangla" and r["language"] == "python"
    assert r["messages"][-1]["content"] == BN
    assert r["messages"][0] == row(0)["messages"][0]  # system prompt অপরিবর্তিত
    assert r["messages"][1]["content"] == BN_Q


def test_rejects_changed_code(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(lambda p: BN_Q if "QUESTION:\n" in p else BN.replace("print(1)", "print(2)")))
    assert report.code_changed == 1 and report.kept == 0 and out(cfg) == []


def test_rejects_english_rewrite(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(lambda p: BN_Q if "QUESTION:\n" in p else f"{CODE}\nThis prints the number one."))
    assert report.not_bangla == 1 and out(cfg) == []


def test_rejects_empty_output(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    assert run_bangla(cfg, Fake(lambda p: BN_Q if "QUESTION:\n" in p else "  ")).empty == 1


def test_skips_rows_already_bangla_and_repeats(make_config, write_rows):
    rows = [row(0), row(1, answer=BN), row(0, suffix="#r2"), row(2, answer=CODE)]
    cfg = setup(make_config, write_rows, rows)
    fake = Fake(both)
    report = run_bangla(cfg, fake)
    assert report.selected == 1 and len(fake.prompts) == 2  # একটা প্রশ্ন, একটা উত্তর
    assert "This prints one." in fake.prompts[1]


def test_share_zero_writes_empty_file(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)], share=0)
    fake = Fake(BN)
    run_bangla(cfg, fake)
    assert fake.prompts == [] and out(cfg) == []


def test_selection_is_seeded_share(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(i) for i in range(10)], share=0.3)
    a, b = Fake(both), Fake(both)
    run_bangla(cfg, a)
    (cfg.work_dir / "bangla" / "bangla.jsonl").unlink()  # আবার শুরু থেকে
    run_bangla(cfg, b)
    assert len(a.prompts) == 6 and a.prompts == b.prompts


def test_prompt_contains_answer_and_rule(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    fake = Fake(both)
    run_bangla(cfg, fake)
    assert fake.prompts[0].startswith(QUESTION_PROMPT)
    assert fake.prompts[0].endswith("QUESTION:\n" + row(0)["messages"][1]["content"])
    assert fake.prompts[1].startswith(REWRITE_PROMPT)
    assert "ANSWER:\n" + row(0)["messages"][-1]["content"] in fake.prompts[1]
    assert "exactly as is" in fake.prompts[1]


def test_missing_sft_jsonl_raises(make_config):
    cfg = load_config(make_config())
    with pytest.raises(EmptyStageError, match="run the data stage first"):
        run_bangla(cfg, Fake(BN))


def test_review_md_written(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(i) for i in range(8)])
    run_bangla(cfg, Fake(both))
    text = (cfg.work_dir / "bangla" / "review.md").read_text(encoding="utf-8")
    assert 1 <= text.count("### ") <= 5
    assert "This prints one." in text and "এই কোড" in text
    report = json.loads((cfg.work_dir / "bangla" / "report.json").read_text())
    assert report["kept"] == 8


# --- final review fixes ---

def test_question_is_rewritten_too(make_config, write_rows):
    """C1: ইংরেজি প্রশ্ন → বাংলা উত্তর শেখানো যাবে না; প্রশ্নও বাংলায় হবে।"""
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(both))
    assert report.kept == 1
    [r] = out(cfg)
    assert r["messages"][1] == {"role": "user", "content": BN_Q}
    assert r["messages"][-1]["content"] == BN


def test_english_question_rewrite_rejected(make_config, write_rows):
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(lambda p: "What does this code do?" if "QUESTION:\n" in p else BN))
    assert report.not_bangla == 1 and out(cfg) == []


def test_truncated_reply_rejected(make_config, write_rows):
    """I3: max_tokens-এ কেটে যাওয়া উত্তর (None) বাদ, truncated গোনা।"""
    cfg = setup(make_config, write_rows, [row(0)])
    report = run_bangla(cfg, Fake(lambda p: None if "ANSWER:\n" in p else BN_Q))
    assert report.truncated == 1 and out(cfg) == []


def test_chunks_are_written_as_they_finish(make_config, write_rows):
    """M3: chunk শেষ হলেই লেখা হয়; পরের chunk-এ crash হলেও আগেরগুলো থাকে।"""
    write_rows("data/sft.jsonl", [row(i) for i in range(5)])
    cfg = load_config(make_config("bangla: {share: 1.0, chunk_size: 2}"))
    calls = []

    def crash_on_third(prompts):
        calls.append(len(prompts))
        if len(calls) == 3:
            raise RuntimeError("GPU died")
        return [both(p) for p in prompts]
    with pytest.raises(RuntimeError):
        run_bangla(cfg, crash_on_third)
    assert len(out(cfg)) == 4


def test_rerun_skips_rows_already_done(make_config, write_rows):
    write_rows("data/sft.jsonl", [row(i) for i in range(5)])
    cfg = load_config(make_config("bangla: {share: 1.0, chunk_size: 2}"))
    first = Fake(both)
    run_bangla(cfg, first)
    second = Fake(both)
    report = run_bangla(cfg, second)
    assert second.prompts == [] and report.kept == 0 and len(out(cfg)) == 5


def test_vllm_settings_come_from_config(make_config, monkeypatch):
    """I4: 32B মডেলের vLLM সেটিং YAML থেকে; length-এ থামলে None।"""
    import sys
    import types

    from finetune.bangla import stage
    seen = {}

    class Out:
        def __init__(self, text, reason):
            self.outputs = [types.SimpleNamespace(text=text, finish_reason=reason)]

    class LLM:
        def __init__(self, **kw):
            seen.update(kw)

        def chat(self, conversations, params):
            return [Out("ok", "stop"), Out("cut", "length")][:len(conversations)]
    fake = types.SimpleNamespace(LLM=LLM, SamplingParams=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, "vllm", fake)
    cfg = load_config(make_config("bangla: {tensor_parallel_size: 2, max_model_len: 4096, "
                                  "gpu_memory_utilization: 0.85}"))
    gen = stage.vllm_generate(cfg)
    assert seen == {"model": cfg.bangla.model, "tensor_parallel_size": 2, "max_model_len": 4096,
                    "gpu_memory_utilization": 0.85}
    assert gen(["a", "b"]) == ["ok", None]
