from finetune.config import MixConfig
from finetune.data.mix import mix
from finetune.data.schema import Example


def exs(lang, n):
    return [Example(id=f"{lang}:{i}", source="m", language=lang,
                    messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])
            for i in range(n)]


def test_big_language_capped():
    out, stats = mix({"python": exs("python", 100), "go": exs("go", 10)},
                     MixConfig(cap_share=0.25, min_examples=5))
    assert stats["python"]["used"] == 27
    assert stats["go"]["used"] == 10
    assert len(out) == 37


def test_small_language_repeated():
    _, s2 = mix({"rust": exs("rust", 3)}, MixConfig(min_examples=8, max_repeat=2, cap_share=1.0))
    assert s2["rust"] == {"available": 3, "used": 6, "repeats": 2}
    _, s3 = mix({"rust": exs("rust", 3)}, MixConfig(min_examples=8, max_repeat=3, cap_share=1.0))
    assert s3["rust"] == {"available": 3, "used": 8, "repeats": 3}


def test_deterministic():
    data = {"python": exs("python", 50), "go": exs("go", 4)}
    cfg = MixConfig(min_examples=10)
    assert [e.id for e in mix(data, cfg)[0]] == [e.id for e in mix(data, cfg)[0]]


def test_repeat_ids_unique():
    out, _ = mix({"rust": exs("rust", 3), "go": exs("go", 2)}, MixConfig(min_examples=8, max_repeat=3))
    ids = [e.id for e in out]
    assert len(ids) == len(set(ids))
    assert any(i.endswith("#r2") for i in ids)
