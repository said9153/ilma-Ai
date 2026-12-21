from finetune.bangla.check import bangla_ratio, same_code, split_prose

CODE = "```python\ndef add(a, b):\n    return a + b\n```"
CODE2 = "```js\nconst x = 1;\n```"


def test_ratio_pure_bangla():
    assert bangla_ratio("এই ফাংশন দুটো সংখ্যা যোগ করে।") == 1.0


def test_ratio_ignores_code():
    assert bangla_ratio(f"এই ফাংশন যোগ করে।\n{CODE}") == 1.0


def test_ratio_ignores_inline_code():
    assert bangla_ratio("এখানে `return_value_here` ফেরত দেয়") == 1.0


def test_ratio_mixed():
    # বাংলা 7 (কার-চিহ্নসহ), ইংরেজি 11 অক্ষর
    assert abs(bangla_ratio("এই function টা add করে") - 7 / 18) < 1e-9


def test_ratio_counts_vowel_signs():
    assert bangla_ratio("কাজ করে") == 1.0


def test_ratio_english_only():
    assert bangla_ratio("This function adds two numbers.") == 0.0


def test_ratio_no_letters():
    assert bangla_ratio("```\nx=1\n```") == 0.0


def test_split_prose_removes_blocks():
    assert "def add" not in split_prose(f"আগে\n{CODE}\nপরে")
    assert "আগে" in split_prose(f"আগে\n{CODE}\nপরে")


def test_same_code_identical_blocks():
    assert same_code(f"Adds numbers.\n{CODE}\nDone. {CODE2}", f"যোগ করে।\n{CODE}\nশেষ। {CODE2}")


def test_same_code_detects_changed_line():
    assert not same_code(f"x\n{CODE}", "y\n" + CODE.replace("a + b", "b + a"))


def test_same_code_detects_dropped_block():
    assert not same_code(f"x\n{CODE}\n{CODE2}", f"y\n{CODE}")


def test_same_code_detects_reordered_blocks():
    assert not same_code(f"{CODE}\n{CODE2}", f"{CODE2}\n{CODE}")


def test_same_code_ignores_tag_case_and_trailing_newline():
    a = "```Python\nprint(1)\n```"
    b = "```python\nprint(1)\n\n```"
    assert same_code(a, b)
