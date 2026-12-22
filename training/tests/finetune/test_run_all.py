"""run_all.sh: নকল python দিয়ে, যা ধাপের নাম লিখে রাখে আর ধাপ অনুযায়ী exit code দেয়।"""

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name == "nt" or shutil.which("bash") is None, reason="needs bash")

SCRIPT = Path(__file__).resolve().parents[2] / "finetune" / "run_all.sh"
TRAINING = SCRIPT.parents[1]
ALL = ["data", "bangla", "sft", "problems", "sample", "execute", "dpo", "eval", "export"]


def fake_python(tmp_path):
    log = tmp_path / "calls.log"
    script = tmp_path / "python"
    script.write_text(f"""#!/bin/sh
if [ "$1" = "-c" ]; then exec {sys.executable} "$@"; fi
echo "$@" >> {log}
stage=$3
code=$(eval echo "\\${{EXIT_$stage:-0}}")
echo "running $stage"
exit $code
""")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script, log


def run_all(make_config, tmp_path, env=None, args=()):
    py, log = fake_python(tmp_path)
    log.unlink(missing_ok=True)
    cfg = make_config()
    full_env = {**os.environ, "PYTHON": str(py), "SKIP_IMAGES": "1", **(env or {})}
    proc = subprocess.run(["bash", str(SCRIPT), str(cfg), *args], cwd=TRAINING, env=full_env,
                          capture_output=True, text=True, timeout=60)
    calls = log.read_text().splitlines() if log.exists() else []
    return proc, calls


def stages(calls):
    return [c.split()[2] for c in calls]


def test_run_all_order_and_resume(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert stages(calls) == ALL
    for c in calls:
        assert ("--resume" in c) == (c.split()[2] in ("sft", "dpo"))
    assert (tmp_path / "work" / "logs" / "eval.log").read_text().strip() == "running eval"


def test_run_all_stops_on_gate_fail(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path, {"EXIT_eval": "3"})
    assert proc.returncode == 3
    assert stages(calls) == ALL[:-1]  # export চলেনি
    assert "release gate failed" in proc.stderr and "eval/report.md" in proc.stderr


def test_run_all_from_stage(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path, {"FROM": "dpo"})
    assert proc.returncode == 0 and stages(calls) == ["dpo", "eval", "export"]
    proc, calls = run_all(make_config, tmp_path, {"FROM": "sft", "TO": "sample"})
    assert stages(calls) == ["sft", "problems", "sample"]


def test_run_all_unknown_stage_exits_2(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path, {"FROM": "train"})
    assert proc.returncode == 2 and "unknown stage" in proc.stderr and calls == []
    proc, _ = run_all(make_config, tmp_path, {"FROM": "eval", "TO": "sft"})
    assert proc.returncode == 2


def test_run_all_stage_error_names_log(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path, {"EXIT_sft": "1"})
    assert proc.returncode == 1 and stages(calls) == ["data", "bangla", "sft"]
    assert "stage sft failed" in proc.stderr and "logs/sft.log" in proc.stderr


def test_run_all_never_prints_token(make_config, tmp_path):
    proc, _ = run_all(make_config, tmp_path, {"HF_TOKEN": "secret123"})
    logs = "".join(p.read_text() for p in (tmp_path / "work" / "logs").glob("*.log"))
    assert "secret123" not in proc.stdout + proc.stderr + logs
    proc, _ = run_all(make_config, tmp_path, {"HF_TOKEN": ""})
    assert "HF_TOKEN is not set" in proc.stderr


def test_run_all_syntax():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_run_all_only_chosen_stages(make_config, tmp_path):
    proc, calls = run_all(make_config, tmp_path, {"ONLY": "export data sft eval"})
    assert proc.returncode == 0, proc.stderr
    assert stages(calls) == ["data", "sft", "eval", "export"]  # ক্রম সবসময় pipeline-এর
    proc, calls = run_all(make_config, tmp_path, {"ONLY": "data train"})
    assert proc.returncode == 2 and "unknown stage" in proc.stderr and calls == []
