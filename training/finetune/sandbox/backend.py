"""মডেলের লেখা কোড আলাদা জায়গায় চালানো।

DockerBackend: আসল sandbox। প্রতিটা প্রোগ্রাম নিজের container-এ চলে, network নেই, root নয়,
ফাইল-সিস্টেম read-only (শুধু /tmp লেখা যায়), memory/CPU/process-এর সীমা আছে।
LocalBackend: শুধু test-এর জন্য, এই মেশিনেই চালায় (network বন্ধ, timeout আছে, আর কোনো সীমা নেই)।
অচেনা কোড কখনো LocalBackend-এ চালাবেন না।
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import signal
import tempfile
import threading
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


def _tail(text: str, limit: int, cut: bool = False) -> str:
    if len(text) <= limit and not cut:
        return text
    return TRUNCATED + (text[max(0, len(text) - limit):] if limit else "")


def make_result(status: Status, exit_code: int | None, stdout: str, stderr: str, seconds: float,
                output_chars: int, cut: tuple[bool, bool] = (False, False)) -> RunResult:
    return RunResult(status, exit_code, _tail(stdout, output_chars, cut[0]), _tail(stderr, output_chars, cut[1]),
                     seconds)


def _byte_limit(output_chars: int) -> int:
    return 4 * output_chars + 4  # UTF-8-এ একটা অক্ষর সর্বোচ্চ ৪ byte


def _pump(stream, buf: bytearray, cut: list[bool], limit: int) -> None:
    """pipe থেকে পড়ে শুধু শেষের limit byte রাখে, যাতে অনবরত print করা কোড host-এর memory না ভরায়।"""
    fd = stream.fileno()
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        buf += chunk
        if len(buf) > limit:
            del buf[:len(buf) - limit]
            cut[0] = True
    stream.close()


def _bounded_run(argv: list[str], timeout: float, limit: int, **kw):
    """(exit code বা timeout হলে None, stdout, stderr, stdout কাটা হয়েছে?, stderr কাটা হয়েছে?)"""
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True, **kw)
    out, err = bytearray(), bytearray()
    out_cut, err_cut = [False], [False]
    readers = [threading.Thread(target=_pump, args=(proc.stdout, out, out_cut, limit), daemon=True),
               threading.Thread(target=_pump, args=(proc.stderr, err, err_cut, limit), daemon=True)]
    for t in readers:
        t.start()
    code: int | None
    try:
        code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        code = None
    for t in readers:
        t.join(timeout=10)
    return code, bytes(out), bytes(err), out_cut[0], err_cut[0]


def _text(data: str | bytes | None) -> str:
    if data is None:
        return ""
    return data.decode("utf-8", "replace") if isinstance(data, bytes) else data


class Backend(Protocol):
    def run(self, runner: Runner, files: dict[str, str]) -> RunResult: ...


def docker_command(runner: Runner, src_dir: Path, name: str, cfg: SandboxConfig) -> list[str]:
    argv = [
        "docker", "run", "--rm", "--name", name,
        "--pull", "never",  # image আগে থেকে নামানো থাকতে হবে; না থাকলে সাথে সাথে exit 125 (error), timeout-এর ভেতরে pull নয়
        "--log-driver", "none",  # output Docker-এর log ফাইলে জমে না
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


def _check_names(files: dict[str, str]) -> None:
    for name in files:
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            raise ValueError(f"bad file name for the sandbox: {name!r}")


def _write_files(directory: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        path = directory / name
        path.write_text(text, encoding="utf-8")
        path.chmod(0o644)  # container-এর ভেতরে nobody (65534) যেন পড়তে পারে
    directory.chmod(0o755)


DAEMON_LOST = ("Cannot connect to the Docker daemon", "failed to connect to the docker API",
               "Error response from daemon")


class DockerBackend:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    def run(self, runner: Runner, files: dict[str, str]) -> RunResult:
        _check_names(files)
        cfg = self.cfg
        name = f"ilma-sbx-{uuid.uuid4().hex[:12]}"
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ilma-sbx-") as tmp:
            src = Path(tmp)
            _write_files(src, files)
            argv = docker_command(runner, src, name, cfg)
            try:
                code, out, err, out_cut, err_cut = _bounded_run(
                    argv, cfg.timeout_s + runner.extra_s, _byte_limit(cfg.output_chars))
            except FileNotFoundError as exc:
                return make_result("error", None, "", f"docker not found: {exc}", 0.0, cfg.output_chars)
        seconds = time.monotonic() - start
        stdout, stderr = _text(out), _text(err)
        if code is None:
            self._remove(name)
            # daemon আটকে গেলে সেটা পরিকাঠামোর সমস্যা, মডেলের timeout নয়
            problem = docker_available()
            status: Status = "error" if problem else "timeout"
            stderr = stderr + (f"\ndocker: {problem}" if problem else "")
        elif code == 0:
            status = "pass"
        elif code in DOCKER_OWN_FAILURES or any(m in stderr for m in DAEMON_LOST):
            status = "error"
        else:
            # daemon মাঝপথে চলে গেলে docker run অন্য code দেয় (1, 137, 255): আবার দেখে নিই
            problem = docker_available()
            status = "error" if problem else "fail"
            stderr = stderr + (f"\ndocker: {problem}" if problem else "")
        return make_result(status, code, stdout, stderr, seconds, cfg.output_chars, (out_cut, err_cut))

    @staticmethod
    def _remove(name: str) -> None:
        for argv in (["docker", "kill", name], ["docker", "rm", "-f", name]):
            try:
                subprocess.run(argv, capture_output=True, timeout=30)
            except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
                log.warning("could not run %s: %s", " ".join(argv), exc)


def missing_images(refs: list[str]) -> list[str]:
    """যেসব image এই মেশিনে নামানো নেই।"""
    missing = []
    for ref in refs:
        try:
            ok = subprocess.run(["docker", "image", "inspect", ref], capture_output=True, timeout=60).returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            ok = False
        if not ok:
            missing.append(ref)
    return missing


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


# local backend-এ (যেমন Kaggle-এ) চালানো কোড যেন token, key বা password দেখতে না পায়
_SECRET = re.compile(r"TOKEN|SECRET|KEY|PASSWORD|PASSWD|CREDENTIAL|^KAGGLE_", re.IGNORECASE)


class LocalBackend:
    """শুধু test-এর জন্য। এখানে memory বা process-এর কোনো সীমা নেই।"""

    def __init__(self, cfg: SandboxConfig):
        if os.environ.get("ILMA_UNSAFE_LOCAL_SANDBOX") != "1":
            raise RuntimeError("local sandbox is for tests only: set ILMA_UNSAFE_LOCAL_SANDBOX=1")
        self.cfg = cfg
        self.unshare = _unshare_works()
        if not self.unshare:
            log.warning("unshare -rn is not available: local sandbox runs WITH network access")

    def run(self, runner: Runner, files: dict[str, str]) -> RunResult:
        _check_names(files)
        cfg = self.cfg
        seconds_allowed = cfg.timeout_s + runner.extra_s
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="ilma-local-") as tmp:
            _write_files(Path(tmp), files)
            env = {k: v for k, v in os.environ.items() if not _SECRET.search(k)}
            env.update({k: v.replace(WORK, tmp) for k, v in runner.env.items()})
            argv = ["timeout", "-s", "KILL", str(seconds_allowed), "bash", "-c", runner.command]
            if self.unshare:
                argv = ["unshare", "-rn"] + argv
            try:
                code, out, err, out_cut, err_cut = _bounded_run(
                    argv, seconds_allowed + 10, _byte_limit(cfg.output_chars), cwd=tmp, env=env)
            except FileNotFoundError as exc:
                return make_result("error", None, "", str(exc), 0.0, cfg.output_chars)
        if code is None:
            status: Status = "timeout"
        elif code == 0:
            status = "pass"
        elif code in (137, -9):  # timeout -s KILL: shell-এ 137, subprocess-এ সিগন্যাল -9
            status = "timeout"
        elif code == 127:
            status = "error"
        else:
            status = "fail"
        return make_result(status, code, _text(out), _text(err), time.monotonic() - start, cfg.output_chars,
                           (out_cut, err_cut))
