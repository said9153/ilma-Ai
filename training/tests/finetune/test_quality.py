from finetune.config import CleanConfig
from finetune.data.quality import extract_code_blocks, quality_problem
from finetune.data.schema import Example

CFG = CleanConfig()


def ex(answer, question="Explain this please"):
    return Example(id="q:0", source="q", messages=[
        {"role": "user", "content": question}, {"role": "assistant", "content": answer}])


def test_bangla_is_fine():
    a = "এই ফাংশনটা একটা তালিকা উল্টে দেয়।\n```python\ndef rev(xs):\n    return xs[::-1]\n```"
    assert quality_problem(ex(a), CFG) is None


def test_replacement_char_rejected():
    assert quality_problem(ex("broken text here \ufffd and more words"), CFG) == "bad_encoding"


def test_control_char_rejected():
    assert quality_problem(ex("bad \x07 bell character in this answer"), CFG) == "bad_encoding"


def test_broken_python_rejected():
    assert quality_problem(ex("Here you go:\n```python\ndef f(:\n```"), CFG) == "python_syntax"


def test_other_languages_not_parsed():
    assert quality_problem(ex("Here you go:\n```rust\nfn main( {\n```"), CFG) is None


def test_length_limits():
    assert quality_problem(ex("short"), CFG) == "too_short"
    assert quality_problem(ex("x" * 30001), CFG) == "too_long"


def test_empty_answer():
    assert quality_problem(ex(""), CFG) == "empty_answer"


def test_extract_blocks():
    blocks = extract_code_blocks("a\n```Python\nprint(1)\n```\nb\n```\nplain\n```")
    assert blocks == [("python", "print(1)"), ("", "plain")]
