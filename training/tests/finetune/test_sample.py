import json

import pytest

from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.execute import stage as execute_stage
from finetune.problems.schema import Problem, append_problems
from finetune.sample import stage
from finetune.sample.prompt import build_messages, user_message
from finetune.sandbox.backend import RunResult


def problem(i, language="python", signature=None, entry_point="add"):
    return Problem(id=f"ps:{i}:{language}", source="ps", language=language, prompt=f"Add two numbers ({i}).",
                   tests="assert add(1, 2) == 3", entry_point=entry_point, signature=signature, reference=None,
                   origin=None)


def test_messages_have_system_and_rules():
    p = problem(0, language="java", signature="static int add(int a, int b)")
    msgs = build_messages(p, "You are Ilma.")
    assert [m["role"] for m in msgs] == ["system", "user"] and msgs[0]["content"] == "You are Ilma."
    text = msgs[1]["content"]
    assert text.startswith("Add two numbers (0).")
    assert "static int add(int a, int b)" in text and "```java" in text
    assert "Do not write a main function" in text and "class Solution" in text
    assert user_message(p) == text


def test_messages_entry_point_fallback():
    text = user_message(problem(0))
    assert "`add`" in text and "```python" in text


def test_messages_fence_tag_for_cpp():
    assert "```cpp" in user_message(problem(0, language="c++", signature="int add(int a, int b)"))


class FakeGenerate:
    def __init__(self, replies=None, raise_on_call=None):
        self.replies = replies
        self.raise_on_call = raise_on_call
        self.calls = 0
        self.seen = []

    def __call__(self, conversations, n):
        self.calls += 1
        if self.raise_on_call == self.calls:
            raise RuntimeError("gpu died")
        self.seen += conversations
        return [list(self.replies) if self.replies else [f"```python\ndef add(a, b):\n    return a + {k}\n```"
                                                         for k in range(n)] for _ in conversations]


@pytest.fixture
def cfg(make_config, tmp_path):
    def _cfg(problems=None, extra="sample: {n: 2, chunk_size: 2}"):
        c = load_config(make_config(extra))
        append_problems(c.work_dir / "problems" / "problems.jsonl", problems or [problem(i) for i in range(5)])
        (c.work_dir / "sft" / "adapter").mkdir(parents=True)
        return c
    return _cfg


def rows(c):
    path = c.work_dir / "sample" / "samples.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_sample_rows_match_execute_contract(cfg):
    c = cfg()
    report = stage.run_sample(c, FakeGenerate())
    got = rows(c)
    assert report.written == 10 and len(got) == 10
    assert set(got[0]) == {"id", "problem_id", "language", "prompt", "response", "tests"}
    assert got[0]["id"] == f"{got[0]['problem_id']}:s0"
    assert len({r["id"] for r in got}) == 10

    class Pass:
        def run(self, runner, files):
            return RunResult("pass", 0, "", "", 0.01)
    result = execute_stage.run_execute(c, Pass())
    assert result.total == 10


def test_sample_skips_truncated(cfg):
    c = cfg()
    report = stage.run_sample(c, FakeGenerate(replies=["```python\nx\n```", None]))
    assert report.truncated == 5 and report.written == 5 and len(rows(c)) == 5


def test_sample_resumes_by_problem(cfg):
    c = cfg()
    with pytest.raises(RuntimeError):
        stage.run_sample(c, FakeGenerate(raise_on_call=2))
    assert len(rows(c)) == 4
    gen = FakeGenerate()
    report = stage.run_sample(c, gen)
    assert len(gen.seen) == 3 and report.done_before == 2
    ids = [r["id"] for r in rows(c)]
    assert len(ids) == len(set(ids)) == 10


def test_sample_max_problems(cfg):
    c = cfg(extra="sample: {n: 2, max_problems: 3}")
    report = stage.run_sample(c, FakeGenerate())
    assert report.problems == 3 and len({r["problem_id"] for r in rows(c)}) == 3


def test_sample_requires_problems(make_config):
    c = load_config(make_config())
    (c.work_dir / "sft" / "adapter").mkdir(parents=True)
    with pytest.raises(EmptyStageError, match="run the problems stage first"):
        stage.run_sample(c, FakeGenerate())


def test_sample_requires_adapter(make_config):
    c = load_config(make_config())
    append_problems(c.work_dir / "problems" / "problems.jsonl", [problem(0)])
    with pytest.raises(EmptyStageError, match="run the sft stage first"):
        stage.run_sample(c, FakeGenerate())
