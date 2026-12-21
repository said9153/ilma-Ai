import json

from finetune.config import load_config
from finetune.execute import stage

from .test_execute import FakeBackend, sample


def test_partial_last_line_is_repaired(make_config, write_rows):
    # লেখার মাঝপথে kill হলে শেষ সারি অর্ধেক থাকে; পরের রান যেন ভেঙে না পড়ে
    write_rows("sample/samples.jsonl", [sample(1), sample(2)])
    cfg = load_config(make_config("sandbox: {backend: local, workers: 1}"))
    out = cfg.work_dir / "execute" / "results.jsonl"
    out.parent.mkdir(parents=True)
    good = {"id": "p1:s1", "problem_id": "p1", "language": "python", "status": "pass",
            "exit_code": 0, "seconds": 0.1, "stdout": "", "stderr": ""}
    out.write_text(json.dumps(good) + '\n{"id": "p2:s2", "problem_id": "p2", "lang', encoding="utf-8")
    fake = FakeBackend()
    report = stage.run_execute(cfg, fake)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["p1:s1", "p2:s2"]
    assert len(fake.programs) == 1 and report.done_before == 1
