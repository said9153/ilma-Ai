from finetune.config import DatasetSpec
from finetune.data.sources import iter_examples, row_to_example


def spec(fmt, fields=None, max_rows=None):
    return DatasetSpec(name="s", hf_id="o/s", split="train", license="mit", format=fmt,
                       fields=fields or {}, max_rows=max_rows)


INSTR = spec("instruction", {"instruction": "q", "response": "a"})


def test_instruction_row():
    ex = row_to_example(INSTR, {"q": "Reverse a string in Go", "a": "```go\nfunc r() {}\n```"}, 7)
    assert ex.id == "s:7" and ex.source == "s"
    assert [m["role"] for m in ex.messages] == ["user", "assistant"]
    assert ex.messages[0]["content"] == "Reverse a string in Go"


def test_messages_row():
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    ex = row_to_example(spec("messages"), row, 0)
    assert ex.answer() == "hello"


def test_messages_bad_role_skipped():
    row = {"messages": [{"role": "tool", "content": "x"}, {"role": "assistant", "content": "y"}]}
    assert row_to_example(spec("messages"), row, 0) is None


def test_commit_row_sets_language():
    row = {"message": "Fix overflow", "old_contents": "fn a() {}", "new_contents": "fn b() {}", "lang": "Rust"}
    ex = row_to_example(spec("commit"), row, 0)
    assert ex.language == "Rust"
    assert ex.answer().startswith("```Rust")
    assert "Fix overflow" in ex.messages[0]["content"]


def test_malformed_rows_return_none():
    for row in ({"q": "x"}, {"q": "x", "a": None}, {"q": "x", "a": 42}, "not a dict"):
        assert row_to_example(INSTR, row, 0) is None


def test_max_rows_applied():
    rows = [{"q": f"q{i}", "a": f"a{i}"} for i in range(10)]
    s = spec("instruction", {"instruction": "q", "response": "a"}, max_rows=4)
    assert len(list(iter_examples(s, lambda *_: rows))) == 4


def test_subsets_and_splits_all_loaded():
    calls = []

    def loader(s, subset, split):
        calls.append((subset, split))
        return [{"q": f"{subset}-{split}", "a": "answer"}]

    s = DatasetSpec(name="m", hf_id="o/m", split=["train", "test"], license="mit", format="instruction",
                    fields={"instruction": "q", "response": "a"}, subsets=["x", "y"])
    out = list(iter_examples(s, loader))
    assert calls == [("x", "train"), ("x", "test"), ("y", "train"), ("y", "test")]
    assert len({e.id for e in out}) == 4 and out[0].id == "m:x:train:0"


def test_text_format_for_eval_prompts():
    s = DatasetSpec(name="p", hf_id="o/p", split="test", license="mit", format="text", fields={"text": "prompt"})
    ex = row_to_example(s, {"prompt": "fn add(a: i32) -> i32 {"}, 0)
    assert ex.text() == "fn add(a: i32) -> i32 {"


def test_whitespace_question_is_malformed():
    assert row_to_example(INSTR, {"q": "   ", "a": "answer"}, 0) is None


def test_hf_loader_falls_back_to_parquet_for_script_datasets(monkeypatch):
    # datasets 4.x আর loading script চালায় না; Hugging Face-এর parquet কপি থেকে পড়া
    import sys
    import types

    from finetune.config import DatasetSpec
    from finetune.data.sources import hf_loader
    calls = []

    def load_dataset(path, name=None, **kw):
        calls.append(kw.get("revision"))
        if kw.get("revision") is None:
            raise RuntimeError("Dataset scripts are no longer supported, but found commitpackft.py")
        return [{"ok": 1}]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    spec = DatasetSpec(name="c", hf_id="bigcode/commitpackft", split="train", license="mit", format="commit")
    assert list(hf_loader(spec, "python", "train")) == [{"ok": 1}]
    assert calls == [None, "refs/convert/parquet"]


def test_hf_loader_other_errors_still_raise(monkeypatch):
    import sys
    import types

    import pytest

    from finetune.config import DatasetSpec
    from finetune.data.sources import hf_loader

    def load_dataset(path, name=None, **kw):
        raise RuntimeError("something else")

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    spec = DatasetSpec(name="c", hf_id="o/d", split="train", license="mit", format="instruction")
    with pytest.raises(RuntimeError, match="something else"):
        hf_loader(spec, None, "train")


def test_max_rows_is_shared_across_subsets():
    from finetune.config import DatasetSpec
    from finetune.data.sources import iter_rows
    spec = DatasetSpec(name="d", hf_id="o/d", split="train", license="mit", format="instruction",
                       subsets=["a", "b", "c"], max_rows=7)
    rows = list(iter_rows(spec, lambda s, subset, split: ({"s": subset} for _ in range(10))))
    got = [r["s"] for _, r in rows]
    assert len(got) == 7 and got.count("a") == 3 and got.count("b") == 2 and got.count("c") == 2


def test_free_gpu_configs_name_commitpackft_languages():
    from pathlib import Path

    from finetune.config import load_config
    for name in ("spark", "kaggle", "colab"):
        cfg = load_config(Path(__file__).resolve().parents[2] / "finetune" / "configs" / f"{name}.yaml")
        commit = next(d for d in cfg.datasets if d.hf_id == "bigcode/commitpackft")
        assert "python" in commit.subsets, name
