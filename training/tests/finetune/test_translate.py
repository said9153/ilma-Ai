import json

import pytest

from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.problems import stage
from finetune.problems.schema import Problem, read_problems
from finetune.problems.translate import check_translation, parse_translation, translation_messages
from finetune.sandbox.backend import RunResult

PY = Problem(id="ps:0:python", source="ps", language="python", prompt="Write a python function add(a, b).",
             tests="assert add(1, 2) == 3", entry_point="add", signature=None, reference="def add(a, b): return a + b",
             origin=None)


def reply(task="Write a function add(a, b) that returns a + b.", sig="function add(a, b)",
          tests="if (add(1, 2) !== 3) throw new Error('x');", sol="function add(a, b) { return a + b; }",
          wrong="function add(a, b) { return a - b; }"):
    return (f"### task\n{task}\n\n### signature\n```javascript\n{sig}\n```\n\n### tests\n```javascript\n{tests}\n```\n\n"
            f"### solution\n```javascript\n{sol}\n```\n\n### wrong\n```javascript\n{wrong}\n```\n")


class MarkerBackend:
    """REFFAIL থাকলে fail, *ERR থাকলে error, WRONGBROKEN থাকলে সবসময় fail (compile হয় না), WRONGPASS থাকলে pass;
    না হলে: wrong (`a - b`) আসল test-এ fail, test ছাড়া (খালি test) pass। pass হলে ফাইলের লেখা stdout-এ, তাই marker থাকে।"""

    def run(self, runner, files):
        text = "\n".join(files.values())
        if "REFFAIL" in text or "WRONGBROKEN" in text:
            return RunResult("fail", 1, "", "", 0.01)
        if "ERR" in text:
            return RunResult("error", 125, "", "docker", 0.01)
        if "WRONGPASS" in text or "a - b" not in text or "add(1, 2)" not in text:
            return RunResult("pass", 0, text, "", 0.01)
        return RunResult("fail", 1, "", "", 0.01)


def test_messages_name_language_and_rules():
    text = "\n".join(m["content"] for m in translation_messages(PY, "java"))
    assert "Java" in text and "class Solution" in text and "public class Main" in text
    assert PY.tests in text and PY.reference in text


def test_parse_translation_five_blocks():
    parts = parse_translation(reply())
    assert set(parts) == {"task", "signature", "tests", "solution", "wrong"}
    assert parts["solution"] == "function add(a, b) { return a + b; }"
    assert parts["task"].startswith("Write a function add")


def test_parse_translation_missing_block_is_none():
    assert parse_translation(reply().split("### wrong")[0]) is None
    assert parse_translation("no sections at all") is None


def test_check_accepts_good():
    assert check_translation(PY, "javascript", parse_translation(reply()), MarkerBackend()) is None


def test_check_rejects_reference_failed():
    parts = parse_translation(reply(sol="function add(a, b) { return 0; } // REFFAIL"))
    assert check_translation(PY, "javascript", parts, MarkerBackend()) == "reference_failed"


def test_check_rejects_wrong_passed():
    # test কখনো fail করে না (vacuous): ভুল সমাধানও pass করে
    parts = parse_translation(reply(wrong="function add(a, b) { return a - b; } // WRONGPASS"))
    assert check_translation(PY, "javascript", parts, MarkerBackend()) == "wrong_passed"


def test_check_sandbox_error_is_its_own_reason():
    # Docker-এর সমস্যা উত্তরের দোষ না (review I2)
    for kw in ({"wrong": "function add(a, b) { return a - b; } // WRONGERR"},
               {"sol": "function add(a, b) { return a + b; } // REFERR"}):
        parts = parse_translation(reply(**kw))
        assert check_translation(PY, "javascript", parts, MarkerBackend()) == "sandbox_error"


def test_check_rejects_wrong_that_does_not_compile():
    # ভুল সমাধান compile-ই না হলে "fail" প্রমাণ করে না যে test কিছু যাচাই করে (review I3)
    parts = parse_translation(reply(wrong="function add(a, b) { return a - b } } // WRONGBROKEN"))
    assert check_translation(PY, "javascript", parts, MarkerBackend()) == "wrong_broken"


SETS = """
problems:
  languages: [javascript, ruby]
  per_language: 10
  chunk_size: 2
  sets:
    - {name: ps, hf_id: o/ps, split: train, license: mit, format: problem, fields: {prompt: q, tests: t, reference: r}}
"""


def py_rows(n=3):
    return [{"q": f"Write a python function f{i}.", "t": f"assert f{i}() == {i}", "r": f"def f{i}(): return {i}"}
            for i in range(n)]


def loader(spec, subset, split):
    return py_rows()


def lic(hf_id):
    return "mit"


class FakeGenerate:
    def __init__(self, bad_lang=None, raise_on_call=None, truncate=False):
        self.calls = 0
        self.convs = 0
        self.bad_lang = bad_lang
        self.raise_on_call = raise_on_call
        self.truncate = truncate

    def __call__(self, conversations, n):
        self.calls += 1
        if self.raise_on_call == self.calls:
            raise RuntimeError("gpu died")
        self.convs += len(conversations)
        out = []
        for conv in conversations:
            text = conv[-1]["content"]
            if self.truncate:
                out.append([None] * n)
            elif self.bad_lang and self.bad_lang in text:
                out.append([reply(sol="REFFAIL")] * n)
            else:
                out.append([reply()] * n)
        return out


@pytest.fixture
def cfg(make_config):
    return load_config(make_config(SETS))


def problems_file(cfg):
    return cfg.work_dir / "problems" / "problems.jsonl"


def test_run_problems_writes_python_then_translations(cfg):
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate())
    probs = read_problems(problems_file(cfg))
    assert [p.language for p in probs[:3]] == ["python"] * 3
    assert sorted(p.id for p in probs[3:]) == sorted(f"ps:{i}:{lang}" for i in range(3) for lang in ("javascript", "ruby"))
    js = next(p for p in probs if p.id == "ps:0:javascript")
    assert js.origin == "ps:0:python" and js.signature == "function add(a, b)" and js.reference
    assert js.prompt.startswith("Write a function add")  # Python-এর কথা নেই এমন কাজের বর্ণনা
    assert report.translated == {"javascript": 3, "ruby": 3}
    assert (cfg.work_dir / "problems" / "report.md").exists()


def test_run_problems_counts_reasons(cfg):
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate(bad_lang="Ruby"))
    assert report.translated == {"javascript": 3, "ruby": 0}
    assert report.rejected["ruby"] == {"reference_failed": 3}


def test_unparsable_rejected(cfg):
    def junk(conversations, n):
        return [["I cannot do that."] * n for _ in conversations]
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), junk)
    assert report.rejected["javascript"] == {"unparsable": 3}


def test_truncated_reply_rejected(cfg):
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate(truncate=True))
    assert report.rejected["javascript"] == {"truncated": 3}


def test_run_problems_resumes(cfg):
    with pytest.raises(RuntimeError, match="gpu died"):
        stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate(raise_on_call=2))
    first = read_problems(problems_file(cfg))
    gen = FakeGenerate()
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), gen)
    probs = read_problems(problems_file(cfg))
    ids = [p.id for p in probs]
    assert len(ids) == len(set(ids)) == 9
    assert gen.convs == 6 - (len(first) - 3)  # শুধু বাকিগুলো আবার লেখানো হয়
    assert report.done_before == len(first) - 3


def test_rejected_not_retried(cfg):
    stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate(bad_lang="Ruby"))
    gen = FakeGenerate()
    stage.run_problems(cfg, loader, lic, MarkerBackend(), gen)
    assert gen.convs == 0


def test_per_language_cap(make_config):
    cfg = load_config(make_config(SETS.replace("per_language: 10", "per_language: 2")))
    report = stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate())
    assert report.translated == {"javascript": 2, "ruby": 2}


def test_no_python_problems_raises(cfg):
    with pytest.raises(EmptyStageError, match="no problems"):
        stage.run_problems(cfg, lambda s, sub, sp: [], lic, MarkerBackend(), FakeGenerate())


def test_report_json(cfg):
    stage.run_problems(cfg, loader, lic, MarkerBackend(), FakeGenerate(bad_lang="Ruby"))
    data = json.loads((cfg.work_dir / "problems" / "report.json").read_text())
    assert data["translated"]["javascript"] == 3 and data["rejected"]["ruby"]["reference_failed"] == 3
    assert data["python"]["kept"] == 3


def test_hf_chat_tiny_returns_n():
    pytest.importorskip("transformers")
    from finetune.generate import hf_chat
    gen = hf_chat("tiny-random", adapter=None, temperature=0.8, top_p=0.95, max_tokens=8, seed=0)
    out = gen([[{"role": "user", "content": "hi"}], [{"role": "user", "content": "yo"}]], 3)
    assert len(out) == 2 and all(len(o) == 3 for o in out)
    assert all(x is None or isinstance(x, str) for o in out for x in o)


class DownBackend(MarkerBackend):
    """Python যাচাই ঠিক চলে, তারপর অনুবাদ যাচাইয়ের সময় Docker বন্ধ।"""

    def run(self, runner, files):
        if runner.language != "python":
            return RunResult("error", 125, "", "Cannot connect to the Docker daemon", 0.01)
        return super().run(runner, files)


def test_sandbox_down_aborts_and_is_retried(cfg):
    c = cfg
    with pytest.raises(RuntimeError, match="sandbox"):
        stage.run_problems(c, loader, lic, DownBackend(), FakeGenerate())
    rejected = c.work_dir / "problems" / "rejected.jsonl"
    assert not rejected.exists() or "sandbox_error" not in rejected.read_text()
    report = stage.run_problems(c, loader, lic, MarkerBackend(), FakeGenerate())
    assert report.translated == {"javascript": 3, "ruby": 3}


def test_single_sandbox_error_not_recorded(cfg):
    import threading

    class OneErr(MarkerBackend):
        def __init__(self):
            self.failed, self.lock = False, threading.Lock()

        def run(self, runner, files):
            with self.lock:
                first = runner.language == "ruby" and not self.failed
                self.failed = self.failed or first
            if first:
                return RunResult("error", 125, "", "docker", 0.01)
            return super().run(runner, files)
    c = cfg
    report = stage.run_problems(c, loader, lic, OneErr(), FakeGenerate())
    assert report.sandbox_errors == 1
    assert "sandbox_error" not in (c.work_dir / "problems" / "rejected.jsonl").read_text()
    again = stage.run_problems(c, loader, lic, MarkerBackend(), FakeGenerate())
    assert again.translated["ruby"] == 3


def test_prompt_fits_counts_tokens():
    pytest.importorskip("transformers")
    from finetune.generate import prompt_fits
    from finetune.tiny_model import build_tiny
    _, tok = build_tiny(0)
    short = [{"role": "user", "content": "hi"}]
    long = [{"role": "user", "content": "word " * 5000}]
    assert prompt_fits(tok, short, max_model_len=512, max_tokens=16)
    assert not prompt_fits(tok, long, max_model_len=512, max_tokens=16)
    # উত্তরের জায়গাও লাগে
    n = len(tok.apply_chat_template(short, add_generation_prompt=True, tokenize=True))
    assert not prompt_fits(tok, short, max_model_len=n + 15, max_tokens=16)
