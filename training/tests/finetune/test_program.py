from finetune.sandbox.program import build_program, extract_code


def test_picks_matching_block():
    text = "Output:\n```text\n3\n```\nCode:\n```python\nprint(3)\n```"
    assert extract_code(text, "python") == "print(3)"


def test_alias_tags_match():
    assert extract_code("```py\nx = 1\n```", "python") == "x = 1"
    assert extract_code("```cpp\nint x;\n```", "c++") == "int x;"
    assert extract_code("```sh\necho hi\n```", "shell") == "echo hi"


def test_untagged_block_used_when_no_match():
    assert extract_code("```\nprint(1)\n```", "python") == "print(1)"


def test_first_of_several_matching_blocks():
    assert extract_code("```python\na = 1\n```\n```python\nb = 2\n```", "python") == "a = 1"


def test_matching_tag_wins_over_earlier_untagged():
    assert extract_code("```\nsetup\n```\n```python\nreal\n```", "python") == "real"


def test_no_code_returns_none():
    assert extract_code("Just add the numbers.", "python") is None
    assert extract_code("```javascript\nconsole.log(1)\n```", "python") is None


def test_build_program_joins_with_blank_line():
    assert build_program("def f():\n  return 1\n\n", "\nassert f() == 1\n") == "def f():\n  return 1\n\nassert f() == 1\n"
