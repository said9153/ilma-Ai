import pytest

from finetune.config import load_config
from finetune.data.license import LicenseError
from finetune.data.pipeline import EmptyStageError
from finetune.problems.load import load_python_problems
from finetune.problems.schema import Problem, append_problems, read_problems
from finetune.sandbox.backend import RunResult

EVAL_PROMPT = "Write a function that returns the longest palindromic substring of the given string s"

SETS = """
eval_sets:
  - {name: he, hf_id: o/he, split: test, license: mit, format: instruction, fields: {instruction: q, response: a}}
problems:
  sets:
    - {name: ps, hf_id: o/ps, split: train, license: mit, format: problem,
       fields: {prompt: question, tests: test_list, entry_point: entry, reference: solution}}
"""


class FakeBackend:
    def __init__(self):
        self.calls = []

    def run(self, runner, files):
        self.calls.append(files)
        text = "\n".join(files.values())
        if "DOCKERDOWN" in text:
            return RunResult("error", 125, "", "docker", 0.01)
        return RunResult("fail", 1, "", "", 0.01) if "BROKEN" in text else RunResult("pass", 0, text, "", 0.01)


def rows():
    return [
        {"question": "Add two numbers a and b.", "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
         "entry": "add", "solution": "def add(a, b):\n    return a + b"},
        {"question": EVAL_PROMPT, "test_list": ["assert lp('aba') == 'aba'"], "entry": "lp", "solution": "def lp(s): return s"},
        {"question": "Add  two numbers a and b.", "test_list": ["assert add(2, 2) == 4"], "entry": "add",
         "solution": "def add(a, b): return a + b"},  # একই প্রশ্ন, শুধু space আলাদা → duplicate
        {"question": "Negate x.", "test_list": ["assert neg(1) == -1"], "entry": "neg", "solution": "BROKEN"},
        {"question": "Square x.", "test_list": "assert sq(3) == 9", "entry": "sq"},  # reference নেই: চালানো হয় না
        {"question": "", "test_list": ["assert f()"]},  # প্রশ্ন নেই
        {"question": "No tests here."},  # test নেই
    ]


def loader(spec, subset, split):
    if spec.name == "he":
        return [{"q": EVAL_PROMPT, "a": "def lp(s):\n    return s"}]
    return rows()


def ok_license(hf_id):
    return "mit"


@pytest.fixture
def cfg(make_config):
    return load_config(make_config(SETS))


def test_problem_roundtrip():
    p = Problem(id="a:0:python", source="a", language="python", prompt="p", tests="t", entry_point="f",
                signature=None, reference="r", origin=None)
    assert Problem.from_dict(p.to_dict()) == p


def test_read_problems_drops_partial_last_line(tmp_path):
    path = tmp_path / "problems.jsonl"
    p = Problem(id="a:0:python", source="a", language="python", prompt="p", tests="t", entry_point=None,
                signature=None, reference=None, origin=None)
    append_problems(path, [p])
    with path.open("a") as f:
        f.write('{"id": "a:1:pyth')
    assert read_problems(path) == [p]
    append_problems(path, [p])
    assert len(read_problems(path)) == 2


def test_load_joins_list_tests(cfg):
    problems, _ = load_python_problems(cfg, loader, ok_license, FakeBackend())
    add = next(p for p in problems if p.entry_point == "add")
    assert add.tests == "assert add(1, 2) == 3\nassert add(0, 0) == 0"
    assert add.id == "ps:0:python" and add.language == "python" and add.source == "ps"


def test_load_drops_contaminated(cfg):
    problems, report = load_python_problems(cfg, loader, ok_license, FakeBackend())
    assert report.contaminated == 1
    assert all(p.entry_point != "lp" for p in problems)


def test_load_drops_duplicates(cfg):
    _, report = load_python_problems(cfg, loader, ok_license, FakeBackend())
    assert report.duplicates == 1


def test_load_drops_failing_reference(cfg):
    fake = FakeBackend()
    problems, report = load_python_problems(cfg, loader, ok_license, fake)
    assert report.failed_check == 1
    assert report.malformed == 2 and report.loaded == 7
    assert sorted(p.entry_point for p in problems) == ["add", "sq"]
    assert report.kept == 2
    assert len(fake.calls) == 2  # শুধু reference আছে এমনগুলো চলে (add, neg)


def test_load_checks_license_first(cfg):
    seen = []

    def bad_license(hf_id):
        raise LicenseError("nope")

    def watching_loader(spec, subset, split):
        seen.append(spec.name)
        return loader(spec, subset, split)

    with pytest.raises(LicenseError):
        load_python_problems(cfg, watching_loader, bad_license, FakeBackend())
    assert seen == []


def test_load_empty_eval_set_raises(cfg):
    def no_eval(spec, subset, split):
        return [] if spec.name == "he" else rows()

    with pytest.raises(EmptyStageError, match="eval set 'he'"):
        load_python_problems(cfg, no_eval, ok_license, FakeBackend())


def test_load_sandbox_error_aborts(cfg):
    # Docker বন্ধ থাকলে সমস্যা চুপচাপ বাদ না দিয়ে থামে, যাতে আবার চালালে সব আবার যাচাই হয় (review I2)
    class Down(FakeBackend):
        def run(self, runner, files):
            return RunResult("error", 125, "", "docker", 0.01)
    with pytest.raises(RuntimeError, match="sandbox"):
        load_python_problems(cfg, loader, ok_license, Down())
