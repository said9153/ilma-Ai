"""মডেলের লেখা কোড আলাদা জায়গায় চালানো।

DockerBackend: আসল sandbox। প্রতিটা প্রোগ্রাম নিজের container-এ চলে, network নেই, root নয়,
ফাইল-সিস্টেম read-only (শুধু /tmp লেখা যায়), memory/CPU/process-এর সীমা আছে।
LocalBackend: শুধু test-এর জন্য, এই মেশিনেই চালায় (network বন্ধ, timeout আছে, আর কোনো সীমা নেই)।
অচেনা কোড কখনো LocalBackend-এ চালাবেন না।
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from finetune.config import SandboxConfig
from finetune.sandbox.runners import WORK, Runner, image_ref

log = logging.getLogger(__name__)

Status = Literal["pass", "fail", "timeout", "error"]
TRUNCATED = "…[truncated]\n"
DOCKER_OWN_FAILURES = {125, 126, 127}  # docker নিজে চালাতে পারেনি (image নেই, command নেই ইত্যাদি)


@dataclass(frozen=True)
class RunResult:
    status: Status
    exit_code: int | None
    stdout: str
    stderr: str
    seconds: float


def _tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return TRUNCATED + (text[len(text) - limit:] if limit else "")


def make_result(status: Status, exit_code: int | None, stdout: str, stderr: str, seconds: float,
                output_chars: int) -> RunResult:
    return RunResult(status, exit_code, _tail(stdout, output_chars), _tail(stderr, output_chars), seconds)


def _text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    return data.decode("utf-8", "replace") if isinstance(data, bytes) else data


class Backend(Protocol):
    def run(self, runner: Runner, program: str) -> RunResult: ...


def docker_command(runner: Runner, src_dir: Path, name: str, cfg: SandboxConfig) -> list[str]:
    argv = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",
        "--user", "65534:65534",
        "--read-only",
        "--tmpfs", f"/tmp:rw,exec,nosuid,size={cfg.tmpfs_mb}m,mode=1777",  # mode না দিলে nobody লিখতে পারে না
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", f"{cfg.memory_mb}m",
        "--memory-swap", f"{cfg.memory_mb}m",
        "--cpus", str(cfg.cpus),
        "--pids-limit", str(cfg.pids),
        "-v", f"{src_dir}:/src:ro",
        "-w", "/tmp",
    ]
    for key, value in runner.env.items():
        argv += ["-e", f"{key}={value}"]
    # ফাইল কপি ব্যর্থ হলে exit 125: এটা পরিকাঠামোর সমস্যা (error), মডেলের ভুল (fail) নয়
    script = f"{{ mkdir -p {WORK} && cp -r /src/. {WORK}/; }} || exit 125; cd {WORK} && {runner.command}"
    return argv + [image_ref(runner, cfg.registry), "sh", "-c", script]


def _write_program(directory: Path, runner: Runner, program: str) -> None:
    path = directory / runner.filename
    path.write_text(program, encoding="utf-8")
    # container-এর ভেতরে nobody (65534) যেন পড়তে পারে
    directory.chmod(0o755)
    path.chmod(0o644)


class DockerBackend:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def run(self, runner: Runner, program: str) -> RunResult:
        cfg = self.cfg
        name = f"ilma-sbx-{uuid.uuid4().hex[:12]}"
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ilma-sbx-") as tmp:
            src = Path(tmp)
            _write_program(src, runner, program)
            argv = docker_command(runner, src, name, cfg)
            try:
                proc = subprocess.run(argv, capture_output=True, timeout=cfg.timeout_s + runner.extra_s)
            except FileNotFoundError as exc:
                return make_result("error", None, "", f"docker not found: {exc}", 0.0, cfg.output_chars)
            except subprocess.TimeoutExpired as exc:
                self._remove(name)
                return make_result("timeout", None, _text(exc.stdout), _text(exc.stderr),
                                   time.monotonic() - start, cfg.output_chars)
        seconds = time.monotonic() - start
        code = proc.returncode
        if code == 0:
            status: Status = "pass"
        elif code in DOCKER_OWN_FAILURES:
            status = "error"
        else:
            status = "fail"
        return make_result(status, code, _text(proc.stdout), _text(proc.stderr), seconds, cfg.output_chars)

    @staticmethod
    def _remove(name: str) -> None:
        for argv in (["docker", "kill", name], ["docker", "rm", "-f", name]):
            try:
                subprocess.run(argv, capture_output=True, timeout=30)
            except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
                log.warning("could not run %s: %s", " ".join(argv), exc)


def docker_available() -> str | None:
    """Docker চালানো গেলে None, না গেলে কেন যায়নি তার লেখা।"""
    try:
        proc = subprocess.run(["docker", "version"], capture_output=True, timeout=30)
    except FileNotFoundError:
        return "docker command not found"
    except subprocess.TimeoutExpired:
        return "docker version timed out"
    if proc.returncode != 0:
        return _text(proc.stderr).strip() or f"docker version exited {proc.returncode}"
    return None


def _unshare_works() -> bool:
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


class LocalBackend:
    """শুধু test-এর জন্য। এখানে memory বা process-এর কোনো সীমা নেই।"""

    def __init__(self, cfg: SandboxConfig):
        if os.environ.get("ILMA_UNSAFE_LOCAL_SANDBOX") != "1":
            raise RuntimeError("local sandbox is for tests only: set ILMA_UNSAFE_LOCAL_SANDBOX=1")
        self.cfg = cfg
        self.unshare = _unshare_works()
        if not self.unshare:
            log.warning("unshare -rn is not available: local sandbox runs WITH network access")

    def run(self, runner: Runner, program: str) -> RunResult:
        cfg = self.cfg
        seconds_allowed = cfg.timeout_s + runner.extra_s
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ilma-local-") as tmp:
            _write_program(Path(tmp), runner, program)
            env = dict(os.environ)
            env.update({k: v.replace(WORK, tmp) for k, v in runner.env.items()})
            argv = ["timeout", "-s", "KILL", str(seconds_allowed), "bash", "-c", runner.command]
            if self.unshare:
                argv = ["unshare", "-rn"] + argv
            try:
                proc = subprocess.run(argv, cwd=tmp, env=env, capture_output=True,
                                      timeout=seconds_allowed + 10)
            except FileNotFoundError as exc:
                return make_result("error", None, "", str(exc), 0.0, cfg.output_chars)
            except subprocess.TimeoutExpired as exc:
                return make_result("timeout", None, _text(exc.stdout), _text(exc.stderr),
                                   time.monotonic() - start, cfg.output_chars)
        code = proc.returncode
        if code == 0:
            status: Status = "pass"
        elif code in (137, -9):  # timeout -s KILL: shell-এ 137, subprocess-এ সিগন্যাল -9
            status = "timeout"
        elif code == 127:
            status = "error"
        else:
            status = "fail"
        return make_result(status, code, _text(proc.stdout), _text(proc.stderr),
                           time.monotonic() - start, cfg.output_chars)
