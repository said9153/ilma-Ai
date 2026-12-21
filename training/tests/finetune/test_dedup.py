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


def test_bangla_near_duplicate():
    base = ("পাইথনে একটা তালিকা উল্টাতে স্লাইস ব্যবহার করা যায় এটা খুব সহজ আর দ্রুত কাজ করে "
            "নতুন তালিকা তৈরি হয় পুরনো তালিকা বদলায় না যদি জায়গায় উল্টাতে চান তাহলে reverse "
            "মেথড ব্যবহার করুন এটা কিছু ফেরত দেয় না শুধু তালিকা বদলে দেয় দুটোই শেখা দরকার")
    words = base.split()
    words[10] = "অন্য"
    d = Deduper(0.85, 128)
    assert d.seen(base) is False
    assert d.seen(" ".join(words)) is True


def test_short_text_does_not_crash():
    d = Deduper(0.85, 128)
    assert d.seen("hi") is False
    assert d.seen("hello") is False
