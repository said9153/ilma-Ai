from finetune.data.dedup import Deduper, exact_key, tokens

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
         "sigma tau upsilon phi chi psi omega").split()


def para(seed, n=100):
    return " ".join(f"{WORDS[(i * seed + i // 7) % len(WORDS)]}{i % 11}" for i in range(n))


def test_tokens_unicode():
    assert tokens("লুপ চালাও, Loop!") == ["লুপ", "চালাও", "loop"]


def test_exact_duplicate_whitespace():
    d = Deduper(0.85, 128)
    assert d.seen("def f():\n  return 1") is False
    assert d.seen("def  f():\n\treturn 1") is True
    assert exact_key("A  b") == exact_key("a b")


def test_near_duplicate_detected():
    d = Deduper(0.85, 128)
    text = para(3)
    changed = text.split()
    changed[30] = "different"
    assert d.seen(text) is False
    assert d.seen(" ".join(changed)) is True


def test_different_texts_kept():
    d = Deduper(0.85, 128)
    assert d.seen(para(3)) is False
    assert d.seen(para(5)) is False


BN = ("তালিকা ফাংশন লুপ চলক মান শর্ত শ্রেণি বস্তু ফাইল পড়া লেখা ভুল সংশোধন পরীক্ষা "
      "সার্ভার ব্রাউজার ডেটা গণনা যোগ গুণ ভাগ তুলনা খোঁজা সাজানো").split()


def test_bangla_near_duplicate():
    words = [f"{BN[(i * 3 + i // 7) % len(BN)]}{BN[i % 5]}" for i in range(100)]
    changed = list(words)
    changed[50] = "অন্যকিছু"
    d = Deduper(0.85, 128)
    assert d.seen(" ".join(words)) is False
    assert d.seen(" ".join(changed)) is True


def test_bangla_unrelated_kept():
    d = Deduper(0.85, 128)
    assert d.seen(" ".join(f"{BN[(i * 3) % len(BN)]}{i}" for i in range(100))) is False
    assert d.seen(" ".join(f"{BN[(i * 7 + 1) % len(BN)]}{i + 500}" for i in range(100))) is False


def test_short_text_does_not_crash():
    d = Deduper(0.85, 128)
    assert d.seen("hi") is False
    assert d.seen("hello") is False


def test_deduper_keeps_only_hash_values():
    d = Deduper(0.85, 128)
    d.seen(para(3))
    assert all(not hasattr(h, "update") for h in d._hashes)
