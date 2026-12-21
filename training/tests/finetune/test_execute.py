import json
import shutil
import subprocess

import pytest

from finetune.config import load_config
from finetune.data.pipeline import EmptyStageError
from finetune.execute import stage
from finetune.sandbox.backend import RunResult
from finetune.sandbox.harness import assemble


def sample(i, language="python", response="```python\nx = 1\n```", tests="assert x == 1"):
    return {"id": f"p{i}:s{i}", "problem_id": f"p{i}", "language": language,
            "prompt": "Set x to 1.", "response": response, "tests": tests}


class FakeBackend:
    """প্রোগ্রামে FAIL / ERROR লেখা থাকলে সেই status, না হলে pass।"""

    def __init__(self, raise_on=None):
        self.programs = []
        self.raise_on = raise_on

    def run(self, runner, files):
        self.programs.append(files)
        program = "\n".join(files.values())
        if self.raise_on and len(self.programs) == self.raise_on:
            raise RuntimeError("boom")
        status = "fail" if "FAIL" in program else "error" if "ERROR" in program else "pass"
        # pass হলে প্রোগ্রামের লেখা stdout-এ, তাই test শেষের চিহ্নও থাকে (আসল প্রোগ্রাম সেটা print করত)
        return RunResult(status, 0 if status == "pass" else 1, program if status == "pass" else "out", "err", 0.1)


SAMPLES = [
    sample(1),
    sample(2, tests="assert x == 2  # FAIL"),
    sample(3, response="I can't write code for this."),
    sample(4, language="kotlin", response="```kotlin\nval x = 1\n```"),
]


@pytest.fixture
def cfg(make_config, write_rows):
    def _cfg(rows=SAMPLES, extra="sandbox: {backend: local, workers: 1}"):
        write_rows("sample/samples.jsonl", rows)
        return load_config(make_config(extra))
    return _cfg


def results(cfg):
    path = cfg.work_dir / "execute" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_statuses_recorded(cfg):
    c = cfg()
    report = stage.run_execute(c, FakeBackend())
    got = {r["id"]: r["status"] for r in results(c)}
    assert got == {"p1:s1": "pass", "p2:s2": "fail", "p3:s3": "no_code", "p4:s4": "unsupported"}
    assert report.total == 4 and report.done_before == 0
    assert report.by_language["python"]["pass"] == 1
    row = results(c)[0]
    assert set(row) == {"id", "problem_id", "language", "status", "exit_code", "seconds", "stdout", "stderr"}


def test_program_is_code_plus_tests(cfg):
    fake = FakeBackend()
    stage.run_execute(cfg([sample(1)]), fake)
    [files] = fake.programs
    plain = assemble("python", "x = 1", "assert x == 1")
    assert files["solution.py"] == plain["solution.py"]
    assert files["main.py"].startswith(plain["main.py"])
    assert files["main.py"].rstrip().splitlines()[-1].startswith('print("ILMA-TESTS-DONE-')


def test_error_is_not_fail(cfg):
    report = stage.run_execute(cfg([sample(1, tests="ERROR")]), FakeBackend())
    assert report.by_language["python"].get("error") == 1
    assert report.by_language["python"].get("fail", 0) == 0


def test_rerun_skips_done(cfg):
    c = cfg()
    stage.run_execute(c, FakeBackend())
    again = FakeBackend()
    report = stage.run_execute(c, again)
    assert again.programs == []
    assert report.done_before == 4 and report.total == 4
    assert len(results(c)) == 4


def test_results_written_as_they_finish(cfg):
    c = cfg([sample(i) for i in range(1, 6)])
    with pytest.raises(RuntimeError, match="boom"):
        stage.run_execute(c, FakeBackend(raise_on=3))
    ids = [r["id"] for r in results(c)]
    assert ids[:2] == ["p1:s1", "p2:s2"]  # শেষ হওয়া দুটো থেকে যায়
    assert "p3:s3" not in ids             # যেটায় crash হলো সেটা লেখা হয় না, পরের বার আবার চলবে


def test_missing_samples_raises(make_config):
    with pytest.raises(EmptyStageError, match="run the sample stage first"):
        stage.run_execute(load_config(make_config()), FakeBackend())


def test_report_md_table(cfg):
    c = cfg()
    stage.run_execute(c, FakeBackend())
    md = (c.work_dir / "execute" / "report.md").read_text()
    assert "| python |" in md
    assert "pass" in md.splitlines()[next(i for i, l in enumerate(md.splitlines()) if l.startswith("| language"))]
    data = json.loads((c.work_dir / "execute" / "report.json").read_text())
    assert data["by_language"]["python"]["pass"] == 1


def _unshare_ok():
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not (_unshare_ok() and shutil.which("python3")), reason="needs unshare and python3")
def test_end_to_end_local(cfg, monkeypatch):
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    c = cfg([sample(1), sample(2, tests="assert x == 2")])
    stage.run_execute(c, stage.make_backend(c))
    assert {r["id"]: r["status"] for r in results(c)} == {"p1:s1": "pass", "p2:s2": "fail"}
