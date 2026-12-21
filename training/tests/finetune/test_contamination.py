from finetune.data.contamination import ContaminationIndex

EVAL = ("Return true if the given list of numbers contains two numbers that are closer to each "
        "other than the given threshold value and false otherwise for every pair")


def test_copied_problem_detected():
    idx = ContaminationIndex([EVAL], n=13)
    assert idx.is_contaminated("Please solve this task: " + EVAL + " Thanks a lot.")


def test_unrelated_text_clean():
    idx = ContaminationIndex([EVAL], n=13)
    assert not idx.is_contaminated("Write a Rust function that parses a CSV file and sums the second column")


def test_case_and_spacing_ignored():
    idx = ContaminationIndex([EVAL], n=13)
    assert idx.is_contaminated("x " + EVAL.upper().replace(" ", "  ") + " y")


def test_short_eval_text():
    idx = ContaminationIndex(["add two numbers"], n=13)
    assert idx.is_contaminated("please add two numbers now")
    assert not idx.is_contaminated("add numbers")


def test_bangla_eval_text():
    bn = "একটা তালিকার সব সংখ্যার যোগফল বের করার ফাংশন লিখুন যেটা খালি তালিকায় শূন্য ফেরত দেয় আর ঋণাত্মক সংখ্যাও নেয়"
    idx = ContaminationIndex([bn], n=13)
    assert idx.is_contaminated("প্রশ্ন: " + bn)
