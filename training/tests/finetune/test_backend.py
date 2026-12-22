import os
import shutil
import subprocess
from pathlib import Path

import pytest

from finetune.config import SandboxConfig
from finetune.sandbox import backend as B
from finetune.sandbox.harness import assemble
from finetune.sandbox.runners import RUNNERS

from .sandbox_cases import CASES

DOCKER = os.getenv("ILMA_DOCKER_TESTS") == "1"


def _unshare_ok() -> bool:
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


# --- Docker command (pure) ---

def test_docker_command_has_every_safety_flag(tmp_path):
    argv = B.docker_command(RUNNERS["python"], tmp_path, "ilma-sbx-x", SandboxConfig())
    joined = " ".join(argv)
    for flag in ["--network none", "--user 65534:65534", "--read-only", "--cap-drop ALL",
                 "--security-opt no-new-privileges", "--rm", "--memory 512m", "--memory-swap 512m",
                 "--cpus 1.0", "--pids-limit 128", "--tmpfs /tmp:rw,exec,nosuid,size=256m",
                 "--name ilma-sbx-x", f"-v {tmp_path}:/src:ro", "docker.io/library/python:3.12-slim"]:
        assert flag in joined, flag
    assert argv[:2] == ["docker", "run"]
    assert argv[-1].endswith("cd /tmp/work && python3 main.py")


def test_docker_command_env(tmp_path):
    argv = B.docker_command(RUNNERS["go"], tmp_path, "n", SandboxConfig())
    assert "GOCACHE=/tmp/work/.gocache" in argv and argv[argv.index("GOCACHE=/tmp/work/.gocache") - 1] == "-e"


def test_truncates_output():
    r = B.make_result("fail", 1, "x" * 4900 + "y" * 100, "", 0.1, output_chars=100)
    assert r.stdout == "…[truncated]\n" + "y" * 100
    assert B.make_result("pass", 0, "short", "", 0.1, output_chars=100).stdout == "short"


def test_docker_missing_is_error(monkeypatch):
    monkeypatch.setenv("PATH", "")
    r = B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "print(1)\n"})
    assert r.status == "error"


def test_docker_daemon_failure_is_error(monkeypatch):
    monkeypatch.setattr(B, "_bounded_run", lambda argv, timeout, limit, **kw: (125, b"", b"Unable to find image", False, False))
    r = B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "print(1)\n"})
    assert r.status == "error" and "Unable to find image" in r.stderr


def test_docker_timeout_kills_container(monkeypatch):
    calls = []
    monkeypatch.setattr(B, "_bounded_run", lambda argv, timeout, limit, **kw: (calls.append(argv), (None, b"", b"", False, False))[1])
    monkeypatch.setattr(B, "docker_available", lambda: None)

    def fake_run(argv, **kw):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    r = B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "while True: pass\n"})
    name = calls[0][calls[0].index("--name") + 1]
    assert r.status == "timeout"
    assert ["docker", "kill", name] in calls


def test_docker_available_reports_problem(monkeypatch):
    monkeypatch.setenv("PATH", "")
    assert B.docker_available()


# --- Local backend (test-only) ---

def test_local_refuses_without_env(monkeypatch):
    monkeypatch.delenv("ILMA_UNSAFE_LOCAL_SANDBOX", raising=False)
    with pytest.raises(RuntimeError, match="tests only"):
        B.LocalBackend(SandboxConfig())


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    return B.LocalBackend(SandboxConfig(backend="local", timeout_s=5))


def _need_tool(lang):
    tool = RUNNERS[lang].command.split()[0]
    if not shutil.which(tool):
        pytest.skip(f"{tool} not installed here")


@pytest.mark.parametrize("lang", sorted(CASES))
def test_local_pass(local, lang):
    _need_tool(lang)
    code, good, _ = CASES[lang]
    r = local.run(RUNNERS[lang], assemble(lang, code, good))
    assert r.status == "pass", r.stderr


@pytest.mark.parametrize("lang", sorted(CASES))
def test_local_fail(local, lang):
    _need_tool(lang)
    code, _, bad = CASES[lang]
    r = local.run(RUNNERS[lang], assemble(lang, code, bad))
    assert r.status == "fail", r.stderr


def test_local_timeout(monkeypatch):
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    import time
    start = time.monotonic()
    r = B.LocalBackend(SandboxConfig(backend="local", timeout_s=1)).run(RUNNERS["python"], {"main.py": "while True:\n    pass\n"})
    assert r.status == "timeout" and time.monotonic() - start < 5


@pytest.mark.skipif(not _unshare_ok(), reason="unshare -rn not available")
def test_local_no_network(local):
    prog = ("import socket, sys\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
            "except OSError:\n    sys.exit(3)\n")
    r = local.run(RUNNERS["python"], {"main.py": prog})
    assert r.status == "fail" and r.exit_code == 3


# --- Real Docker (CI only: ILMA_DOCKER_TESTS=1) ---

docker_only = pytest.mark.skipif(not DOCKER, reason="set ILMA_DOCKER_TESTS=1 (needs Docker and pulled images)")


@pytest.fixture
def docker():
    return B.DockerBackend(SandboxConfig())


@docker_only
@pytest.mark.parametrize("lang", sorted(CASES))
def test_docker_pass(docker, lang):
    code, good, _ = CASES[lang]
    r = docker.run(RUNNERS[lang], assemble(lang, code, good))
    assert r.status == "pass", r.stderr


@docker_only
@pytest.mark.parametrize("lang", sorted(CASES))
def test_docker_fail(docker, lang):
    code, _, bad = CASES[lang]
    r = docker.run(RUNNERS[lang], assemble(lang, code, bad))
    assert r.status == "fail", r.stderr


@docker_only
def test_docker_no_network(docker):
    prog = ("import socket, sys\ntry:\n    socket.create_connection(('1.1.1.1', 80), timeout=2)\n"
            "except OSError:\n    sys.exit(3)\n")
    r = docker.run(RUNNERS["python"], {"main.py": prog})
    assert r.status == "fail" and r.exit_code == 3


@docker_only
def test_docker_timeout_leaves_no_container():
    r = B.DockerBackend(SandboxConfig(timeout_s=2)).run(RUNNERS["python"], {"main.py": "while True:\n    pass\n"})
    assert r.status == "timeout"
    left = subprocess.run(["docker", "ps", "-aq", "--filter", "name=ilma-sbx-"], capture_output=True, text=True)
    assert left.stdout.strip() == ""


@docker_only
def test_docker_runs_as_nobody(docker):
    r = docker.run(RUNNERS["python"], {"main.py": "import os\nprint(os.getuid())\n"})
    assert r.status == "pass" and r.stdout.strip() == "65534"


def test_cases_cover_every_runner():
    assert set(CASES) == set(RUNNERS)


def test_src_dir_readable_by_nobody(monkeypatch):
    seen = {}

    def fake(argv, timeout, limit, **kw):
        src = Path(argv[argv.index("-v") + 1].split(":")[0])
        seen["dir"] = oct(src.stat().st_mode & 0o777)
        seen["file"] = oct((src / "main.py").stat().st_mode & 0o777)
        return 0, b"", b"", False, False
    monkeypatch.setattr(B, "_bounded_run", fake)
    B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "print(1)\n"})
    assert seen == {"dir": "0o755", "file": "0o644"}


def test_tmpfs_writable_by_nobody(tmp_path):
    # tmpfs-এর mode না দিলে image-এর /tmp-এর অনুমতি থেকে যায়, তখন nobody লিখতে পারে না
    argv = B.docker_command(RUNNERS["python"], tmp_path, "n", SandboxConfig())
    assert argv[argv.index("--tmpfs") + 1] == "/tmp:rw,exec,nosuid,size=256m,mode=1777"


def test_setup_failure_is_error_not_fail(monkeypatch):
    # ফাইল কপি করতেই না পারলে সেটা পরিকাঠামোর সমস্যা: exit 125 → error
    argv = B.docker_command(RUNNERS["python"], Path("/x"), "n", SandboxConfig())
    script = argv[-1]
    assert script.startswith("{ mkdir -p /tmp/work && cp -r /src/. /tmp/work/; } || exit 125;")
    assert 125 in B.DOCKER_OWN_FAILURES


# --- final review fixes ---

def _fake_docker(monkeypatch, code, stderr, daemon_problem=None):
    monkeypatch.setattr(B, "_bounded_run", lambda argv, timeout, limit, **kw: (code, b"", stderr.encode(), False, False))
    monkeypatch.setattr(B, "docker_available", lambda: daemon_problem)


def test_daemon_lost_mid_run_is_error(monkeypatch):
    # daemon হারালে docker run exit 1 দেয় (125 নয়); এটা মডেলের ভুল নয়
    _fake_docker(monkeypatch, 1, "failed to connect to the docker API at unix:///x.sock", "daemon down")
    assert B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "x"}).status == "error"


def test_daemon_down_rechecked_on_failure(monkeypatch):
    _fake_docker(monkeypatch, 137, "", "Cannot connect to the Docker daemon")
    assert B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "x"}).status == "error"


def test_ordinary_failure_still_fail(monkeypatch):
    _fake_docker(monkeypatch, 1, "AssertionError", None)
    assert B.DockerBackend(SandboxConfig()).run(RUNNERS["python"], {"main.py": "x"}).status == "fail"


def test_never_pulls_inside_timeout(tmp_path):
    argv = B.docker_command(RUNNERS["python"], tmp_path, "n", SandboxConfig())
    assert argv[argv.index("--pull") + 1] == "never"
    assert argv[argv.index("--log-driver") + 1] == "none"


def test_missing_images(monkeypatch):
    def fake_run(argv, **kw):
        return subprocess.CompletedProcess(argv, 0 if "python" in argv[-1] else 1, b"", b"")
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    assert B.missing_images(["docker.io/library/python:3.12-slim", "docker.io/library/swift:6.0"]) == \
        ["docker.io/library/swift:6.0"]


def test_endless_output_does_not_fill_memory(local):
    # ভুল কোড অনবরত print করলে host-এর memory যেন না ভরে
    import resource
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    cfg = SandboxConfig(backend="local", timeout_s=2, output_chars=100)
    r = B.LocalBackend(cfg).run(RUNNERS["python"], {"main.py": "import sys\nwhile True:\n    sys.stdout.write('x' * 65536)\n"})
    grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    assert r.status == "timeout"
    assert r.stdout.startswith("…[truncated]\n") and len(r.stdout) <= 100 + len("…[truncated]\n")
    assert grown_mb < 100, grown_mb


def test_local_typescript_enum(local):
    _need_tool("typescript")
    prog = "enum Color { Red, Green }\nclass P { constructor(private x: number) {} get(): number { return this.x; } }\n" \
           "if (Color.Green !== 1 || new P(3).get() !== 3) { throw new Error('wrong'); }\n"
    r = local.run(RUNNERS["typescript"], {"main.ts": prog})
    assert r.status == "pass", r.stderr


def test_local_hides_secrets_from_programs(local, monkeypatch):
    # Kaggle-এ local backend চলে; মডেলের লেখা কোড যেন token না দেখে
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "KAGGLE_KEY", "MY_API_SECRET", "GITHUB_TOKEN"):
        monkeypatch.setenv(key, "secret123")
    monkeypatch.setenv("ILMA_HARMLESS", "ok")
    code = "import os\nprint(sorted(k for k, v in os.environ.items() if 'secret123' in v), os.environ.get('ILMA_HARMLESS'))\n"
    r = local.run(RUNNERS["python"], {"main.py": code})
    assert r.status == "pass" and "[] ok" in r.stdout
