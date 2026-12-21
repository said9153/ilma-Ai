import json

import pytest

from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.data.schema import write_jsonl
from finetune.dpo.pairs import build_pairs


def make(c, answers):
    """answers: {problem_id: [(response, status), ...]}"""
    samples, results = [], []
    for pid, items in answers.items():
        lang = pid.rsplit(":", 1)[1]
        for k, (resp, status) in enumerate(items):
            sid = f"{pid}:s{k}"
            samples.append({"id": sid, "problem_id": pid, "language": lang, "prompt": f"Solve {pid}.",
                            "response": resp, "tests": "t"})
            if status is not None:
                results.append({"id": sid, "problem_id": pid, "language": lang, "status": status, "exit_code": 0,
                                "seconds": 0.1, "stdout": "", "stderr": ""})
    write_jsonl(c.work_dir / "sample" / "samples.jsonl", samples)
    write_jsonl(c.work_dir / "execute" / "results.jsonl", results)


def pairs(c):
    out = []
    for name in ("pairs_train.jsonl", "pairs_val.jsonl"):
        path = c.work_dir / "dpo" / name
        out += [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    return out


@pytest.fixture
def cfg(make_config):
    def _cfg(extra="dpo: {val_fraction: 0}"):
        return load_config(make_config(extra))
    return _cfg


def test_pairs_from_mixed_problem(cfg):
    c = cfg()
    make(c, {"a:python": [("good", "pass"), ("bad", "fail")]})
    report = build_pairs(c)
    got = pairs(c)
    assert report.pairs_train == 1 and len(got) == 1
    row = got[0]
    assert row["chosen"] == [{"role": "assistant", "content": "good"}]
    assert row["rejected"] == [{"role": "assistant", "content": "bad"}]
    assert row["prompt"] == [{"role": "system", "content": "You are Ilma."}, {"role": "user", "content": "Solve a:python."}]
    assert row["problem_id"] == "a:python" and row["language"] == "python"


def test_all_pass_and_all_fail_give_no_pairs(cfg):
    c = cfg()
    make(c, {"a:python": [("x", "pass"), ("y", "pass")], "b:python": [("x", "fail"), ("y", "timeout")],
             "c:python": [("g", "pass"), ("b", "fail")]})
    report = build_pairs(c)
    assert (report.all_pass, report.all_fail, report.mixed) == (1, 1, 1)
    assert {p["problem_id"] for p in pairs(c)} == {"c:python"}


def test_error_never_rejected(cfg):
    c = cfg()
    make(c, {"a:python": [("good", "pass"), ("broken docker", "error"), ("kotlin", "unsupported")],
             "b:python": [("g", "pass"), ("b", "fail")]})
    build_pairs(c)
    assert all(p["rejected"][0]["content"] not in ("broken docker", "kotlin") for p in pairs(c))
    assert {p["problem_id"] for p in pairs(c)} == {"b:python"}


def test_no_code_and_timeout_can_be_rejected(cfg):
    c = cfg("dpo: {val_fraction: 0, pairs_per_problem: 5}")
    make(c, {"a:python": [("good", "pass"), ("no code here", "no_code"), ("loops", "timeout")]})
    build_pairs(c)
    assert sorted(p["rejected"][0]["content"] for p in pairs(c)) == ["loops", "no code here"]


def test_identical_texts_not_paired(cfg):
    c = cfg()
    # একই উত্তর একবার pass আর একবার fail (অস্থির test): জোড়ায় নেওয়া যাবে না
    make(c, {"a:python": [("same  code", "pass"), ("same code", "fail")], "b:python": [("g", "pass"), ("b", "fail")]})
    build_pairs(c)
    for p in pairs(c):
        assert p["chosen"][0]["content"].split() != p["rejected"][0]["content"].split()
    assert {p["problem_id"] for p in pairs(c)} == {"b:python"}


def test_pairs_per_problem_cap(cfg):
    c = cfg()
    make(c, {"a:python": [(f"good{i}", "pass") for i in range(4)] + [(f"bad{i}", "fail") for i in range(4)]})
    build_pairs(c)
    got = pairs(c)
    assert len(got) == 2
    assert len({p["chosen"][0]["content"] for p in got}) == 2 and len({p["rejected"][0]["content"] for p in got}) == 2


def test_val_split_by_problem(cfg):
    c = cfg("dpo: {val_fraction: 0.3}")
    make(c, {f"p{i}:python": [(f"g{i}a", "pass"), (f"g{i}b", "pass"), (f"b{i}a", "fail"), (f"b{i}b", "fail")]
             for i in range(10)})
    report = build_pairs(c)
    read = lambda n: [json.loads(x) for x in (c.work_dir / "dpo" / n).read_text().splitlines()]
    train, val = read("pairs_train.jsonl"), read("pairs_val.jsonl")
    assert {p["problem_id"] for p in train}.isdisjoint({p["problem_id"] for p in val})
    assert len({p["problem_id"] for p in val}) == 3
    assert report.pairs_val == len(val) == 6 and report.pairs_train == 14


def test_deterministic_with_seed(cfg):
    c = cfg("dpo: {val_fraction: 0.3}")
    make(c, {f"p{i}:python": [(f"g{i}{k}", "pass") for k in range(3)] + [(f"b{i}{k}", "fail") for k in range(3)]
             for i in range(6)})
    build_pairs(c)
    first = pairs(c)
    build_pairs(c)
    assert pairs(c) == first


def test_missing_results_raises(cfg):
    c = cfg()
    write_jsonl(c.work_dir / "sample" / "samples.jsonl", [])
    with pytest.raises(EmptyStageError, match="run the execute stage first"):
        build_pairs(c)


def test_no_pairs_raises(cfg):
    c = cfg()
    make(c, {"a:python": [("x", "pass"), ("y", "pass")]})
    with pytest.raises(EmptyStageError, match="no pairs"):
        build_pairs(c)


def test_report_by_language(cfg):
    c = cfg()
    make(c, {"a:python": [("g", "pass"), ("b", "fail")], "b:go": [("g", "pass"), ("h", "pass")],
             "c:go": [("g", None), ("b", "fail")]})
    report = build_pairs(c)
    assert report.by_language["go"]["all_pass"] == 1 and report.by_language["python"]["pairs"] == 1
    assert report.by_language["go"]["passed"] == 2 and report.by_language["go"]["samples"] == 3
    assert "| go |" in (c.work_dir / "dpo" / "pairs_report.md").read_text()


def test_pair_rows_are_trl_conversational(cfg):
    pytest.importorskip("trl")
    from trl.data_utils import is_conversational
    c = cfg()
    make(c, {"a:python": [("good", "pass"), ("bad", "fail")]})
    build_pairs(c)
    assert is_conversational(pairs(c)[0])
