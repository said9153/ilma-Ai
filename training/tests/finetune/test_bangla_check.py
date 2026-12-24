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


BANGLISH = "ei function ta list theke duplicate gulo bad dey, tarpor notun list return kore."
ENGLISH = "This function removes duplicates from the list and then returns a new list."


def test_devanagari_ratio():
    from finetune.bangla.check import devanagari_ratio
    assert devanagari_ratio("यह फ़ंक्शन सूची लौटाता है") > 0.9
    assert devanagari_ratio("এটা বাংলা") == 0.0


def test_banglish_score_counts_bengali_words_in_latin_letters():
    from finetune.bangla.check import banglish_score
    hits, share = banglish_score(f"```python\nprint(1)\n```\n{BANGLISH}")
    assert hits >= 5 and share > 0.3
    assert banglish_score(ENGLISH)[0] == 0


def test_is_language_per_target():
    from finetune.bangla.check import is_language
    assert is_language("এই কোড এক প্রিন্ট করে।", "bn", 0.5)
    assert is_language("यह कोड एक प्रिंट करता है।", "hi", 0.5)
    assert is_language(BANGLISH, "banglish", 0.5)
    assert is_language("ei code ta ki kore?", "banglish", 0.5)
    assert not is_language(ENGLISH, "banglish", 0.5)
    assert not is_language("এই ফাংশন ami kore তালিকা থেকে বাদ দেয়", "banglish", 0.5)
    assert not is_language(ENGLISH, "hi", 0.5) and not is_language(BANGLISH, "bn", 0.5)


def test_casual_banglish_spellings_pass():
    from finetune.bangla.check import is_language
    for text in ("list sort korar upay ki?", "Python e list reverse kemne kori?",
                 "ami eta korsi kintu valo kaj kortese na", "error ase, kno hoise bujhtesi na"):
        assert is_language(text, "banglish", 0.5), text


def test_short_tokens_alone_do_not_make_english_banglish():
    from finetune.bangla.check import is_language
    assert not is_language("Use a hash map: ta, ti, ar values are stored, then er is computed. Ke is the key.",
                           "banglish", 0.5)
    assert not is_language("Sort it in place?", "banglish", 0.5)
