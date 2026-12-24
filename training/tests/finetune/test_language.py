from finetune.data.language import detect_language
from finetune.data.languages import ALIASES, canonical
from finetune.data.schema import Example


def ex(answer, language=None):
    return Example(id="l:0", source="l", language=language, messages=[
        {"role": "user", "content": "q"}, {"role": "assistant", "content": answer}])


def test_explicit_language_wins():
    assert detect_language(ex("```python\nx=1\n```", language="golang")) == "go"


def test_from_fence():
    a = "```cpp\nint a;\n```\n```c++\nint b;\n```\n```python\nx=1\n```"
    assert detect_language(ex(a)) == "c++"


def test_unknown():
    assert detect_language(ex("just words, no code")) == "unknown"
    assert detect_language(ex("```\nplain\n```")) == "unknown"


def test_unknown_tag_kept_lowercase():
    assert detect_language(ex("```Brainfuck\n+++\n```")) == "brainfuck"


def test_aliases_cover_many_languages():
    assert len(set(ALIASES.values())) >= 80
    assert canonical("TS") == "typescript" and canonical("cs") == "c#" and canonical(None) is None


def test_non_code_tags_ignored():
    assert canonical("text") is None and canonical("Output") is None
    assert detect_language(ex("```text\nhello\n```\n```rust\nfn main() {}\n```")) == "rust"
