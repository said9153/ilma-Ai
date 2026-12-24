import dataclasses

import pytest
import yaml

from finetune.__main__ import main
from finetune.config import DatasetSpec, load_config
from finetune.data import pipeline
from finetune.data.license import ALLOWED_LICENSES, LicenseError
from finetune.data.pipeline import EmptyStageError, run_data
from finetune.data.schema import read_jsonl

EVAL_Q = ("Return true if the given list of numbers contains two numbers that are closer to each "
          "other than the given threshold value and false otherwise")


def clean_answer(i):
    topics = ["sorting", "hashing", "parsing", "caching", "logging", "retries"]
    return (f"Here is a {topics[i]} helper written for production use with clear names.\n"
            f"```python\ndef {topics[i]}_{i}(x):\n    return x + {i}\n```")


def rows():
    go = {"q": "Reverse a string in Go", "a": "Use a rune slice so Unicode works.\n```go\nfunc r(s string) string { return s }\n```"}
    return [
        go, dict(go),  # হুবহু duplicate
        {"q": "Connect to AWS", "a": "key = 'AKIA" + "B" * 16 + "' then call the client and you are done"},
        {"q": "Broken", "a": "Try this snippet please:\n```python\ndef f(:\n```"},
        {"q": EVAL_Q, "a": "Compare every pair of numbers and return early when close."},
        {"q": "Rust-এ ownership কী?", "a": "ownership মানে প্রতিটা মানের একজন মালিক থাকে।\n```rust\nlet s = String::new();\n```"},
        {"q": "missing answer"},
    ] + [{"q": f"Write helper {i}", "a": clean_answer(i)} for i in range(6)]


class FakeSource:
    def __init__(self, data):
        self.data, self.calls = data, 0

    def __call__(self, spec, subset=None, split=None):
        self.calls += 1
        return self.data[spec.name]


def make_cfg(tmp_path, **mix):
    cfg = load_config("finetune/configs/tiny.yaml")
    ev = DatasetSpec(name="ev", hf_id="o/ev", split="test", license="mit", format="instruction",
                     fields={"instruction": "q", "response": "a"})
    return dataclasses.replace(cfg, work_dir=tmp_path, eval_sets=[ev],
                               mix=dataclasses.replace(cfg.mix, **mix))


def data_for(rows_):
    return {"fake": rows_, "ev": [{"q": EVAL_Q, "a": "solution"}]}


def lic(spec_license="mit"):
    return lambda hf_id: spec_license


def test_end_to_end_tiny(tmp_path):
    report = run_data(make_cfg(tmp_path), loader=FakeSource(data_for(rows())), fetch_license=lic())
    assert report.counts == {"loaded": 13, "skipped_malformed": 1, "secrets": 1, "quality": 1,
                             "duplicates": 1, "contaminated": 1, "kept": 8}
    out = tmp_path / "data"
    train = list(read_jsonl(out / "sft.jsonl"))
    val = list(read_jsonl(out / "val.jsonl"))
    assert train and val
    assert all(r["messages"][0]["role"] == "system" for r in train + val)
    assert report.train == len(train) and report.val == len(val)
    assert "| rust |" in (out / "report.md").read_text(encoding="utf-8")
    assert (out / "report.json").exists()


def test_license_failure_loads_nothing(tmp_path):
    src = FakeSource(data_for(rows()))
    with pytest.raises(LicenseError):
        run_data(make_cfg(tmp_path), loader=src, fetch_license=lic("gpl-3.0"))
    assert src.calls == 0


def test_all_filtered_raises(tmp_path):
    bad = [{"q": f"q{i}", "a": f"password = 'supersecretvalue{i}' is what you need here"} for i in range(4)]
    with pytest.raises(EmptyStageError, match="secrets"):
        run_data(make_cfg(tmp_path), loader=FakeSource(data_for(bad)), fetch_license=lic())
    assert not (tmp_path / "data" / "sft.jsonl").exists()


def test_val_has_no_repeats(tmp_path):
    run_data(make_cfg(tmp_path, min_examples=10, max_repeat=3, val_fraction=0.3),
             loader=FakeSource(data_for(rows())), fetch_license=lic())
    val = list(read_jsonl(tmp_path / "data" / "val.jsonl"))
    assert val and all("#r" not in r["id"] for r in val)


def test_cli_data_tiny(tmp_path, monkeypatch):
    raw = yaml.safe_load(open("finetune/configs/tiny.yaml", encoding="utf-8"))
    raw["work_dir"] = str(tmp_path / "run")
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(pipeline, "hf_loader", FakeSource({"fake": rows()}))
    monkeypatch.setattr(pipeline, "hf_fetch_license", lic())
    assert main(["data", "--config", str(cfg_path)]) == 0
    assert (tmp_path / "run" / "data" / "sft.jsonl").exists()


def test_cli_license_error_returns_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "hf_loader", FakeSource({"fake": rows()}))
    monkeypatch.setattr(pipeline, "hf_fetch_license", lic("gpl-3.0"))
    raw = yaml.safe_load(open("finetune/configs/tiny.yaml", encoding="utf-8"))
    raw["work_dir"] = str(tmp_path)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["data", "--config", str(p)]) == 1
    assert "gpl-3.0" in capsys.readouterr().err


def test_spark_config_loads():
    cfg = load_config("finetune/configs/spark.yaml")
    assert cfg.base_model == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    for spec in cfg.datasets:  # eval set-এ লাইসেন্স যাচাই হয় না
        assert spec.license.strip().lower() in ALLOWED_LICENSES


def test_eval_set_with_wrong_fields_fails(tmp_path):
    data = data_for(rows())
    data["ev"] = [{"wrong": EVAL_Q}]
    with pytest.raises(EmptyStageError, match="eval set 'ev'"):
        run_data(make_cfg(tmp_path), loader=FakeSource(data), fetch_license=lic())


def test_eval_sets_skip_license_gate(tmp_path):
    def cards(hf_id):
        return "other" if hf_id == "o/ev" else "mit"
    report = run_data(make_cfg(tmp_path), loader=FakeSource(data_for(rows())), fetch_license=cards)
    assert report.eval_counts == {"ev": {"loaded": 1, "malformed": 0}}


def test_dataset_system_message_replaced(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg = dataclasses.replace(cfg, datasets=[dataclasses.replace(cfg.datasets[0], format="messages",
                                                                 fields={})])
    msgs = [{"role": "system", "content": "You are SomeOtherBot."},
            {"role": "user", "content": "Write a Go hello world please"},
            {"role": "assistant", "content": "Here it is:\n```go\nfmt.Println(\"hi\")\n```"}]
    data = {"fake": [{"messages": msgs}], "ev": [{"q": EVAL_Q, "a": "solution"}]}
    run_data(cfg, loader=FakeSource(data), fetch_license=lic())
    rows_ = list(read_jsonl(tmp_path / "data" / "sft.jsonl")) + list(read_jsonl(tmp_path / "data" / "val.jsonl"))
    assert all(r["messages"][0]["content"] == cfg.system_prompt for r in rows_)
    assert all(m["role"] != "system" for r in rows_ for m in r["messages"][1:])


def test_spark_config_has_multilang_eval_sets():
    cfg = load_config("finetune/configs/spark.yaml")
    names = {e.name for e in cfg.eval_sets}
    assert {"humaneval", "mbpp", "humanevalplus", "mbppplus", "multipl-e"} <= names
    assert any(d.subsets for d in cfg.datasets)
