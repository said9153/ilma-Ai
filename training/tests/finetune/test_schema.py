from finetune.data.schema import Example, read_jsonl, write_jsonl


def ex(*pairs):
    return Example(id="t:0", source="t", messages=[{"role": r, "content": c} for r, c in pairs])


def test_roundtrip(tmp_path):
    e = ex(("user", "লুপ কীভাবে কাজ করে?"), ("assistant", "for লুপ প্রতিটা উপাদানে চলে।"))
    e.language = "python"
    p = tmp_path / "d" / "x.jsonl"
    assert write_jsonl(p, [e.to_dict()]) == 1
    back = [Example.from_dict(d) for d in read_jsonl(p)]
    assert back == [e]
    assert "লুপ কীভাবে" in p.read_text(encoding="utf-8")


def test_answer_is_last_assistant():
    e = ex(("user", "a"), ("assistant", "first"), ("user", "b"), ("assistant", "second"))
    assert e.answer() == "second"


def test_answer_empty_without_assistant():
    assert ex(("user", "a")).answer() == ""


def test_text_joins_all():
    t = ex(("user", "question here"), ("assistant", "answer here")).text()
    assert "question here" in t and "answer here" in t
