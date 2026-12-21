from finetune.data.schema import Example, write_jsonl
from finetune.sft.convert import load_rows, to_prompt_completion

from .conftest import row

S = {"role": "system", "content": "sys"}
U = {"role": "user", "content": "q"}
A = {"role": "assistant", "content": "a"}


def ex(messages):
    return Example(id="x", source="s", messages=messages)


def test_single_turn():
    assert to_prompt_completion(ex([S, U, A])) == {"prompt": [S, U], "completion": [A]}


def test_multi_turn_trains_last_answer_only():
    last = {"role": "assistant", "content": "final"}
    r = to_prompt_completion(ex([S, U, A, U, last]))
    assert r["prompt"] == [S, U, A, U] and r["completion"] == [last]


def test_rejects_last_not_assistant():
    assert to_prompt_completion(ex([S, U])) is None


def test_rejects_empty_answer():
    assert to_prompt_completion(ex([S, U, {"role": "assistant", "content": "  \n"}])) is None


def test_rejects_no_user():
    assert to_prompt_completion(ex([S, A])) is None


def test_load_rows_counts_skipped(tmp_path):
    p = tmp_path / "a.jsonl"
    bad = row(2)
    bad["messages"] = bad["messages"][:2]
    write_jsonl(p, [row(0), row(1), bad])
    rows, skipped = load_rows([p])
    assert len(rows) == 2 and skipped == 1


def test_load_rows_merges_files_in_order_and_ignores_missing(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(a, [row(0, user="first")])
    write_jsonl(b, [row(1, user="second")])
    rows, skipped = load_rows([a, tmp_path / "missing.jsonl", b])
    assert [r["prompt"][-1]["content"] for r in rows] == ["first", "second"] and skipped == 0


def test_bangla_text_unchanged(tmp_path):
    p = tmp_path / "a.jsonl"
    write_jsonl(p, [row(0, answer="এই কোড এক প্রিন্ট করে।")])
    rows, _ = load_rows([p])
    assert rows[0]["completion"][0]["content"] == "এই কোড এক প্রিন্ট করে।"
