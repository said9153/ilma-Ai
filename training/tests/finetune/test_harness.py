import os
import shutil

import pytest

from finetune.config import SandboxConfig
from finetune.sandbox import backend as B
from finetune.sandbox.harness import assemble
from finetune.sandbox.program import extract_code
from finetune.sandbox.runners import RUNNERS

from .sandbox_cases import CASES, CHAT_CASES


def test_python_main_guard_not_run():
    files = assemble("python", 'def add(a,b): return a+b\nif __name__ == "__main__":\n    print(add(int(input()), 1))',
                     "assert add(1,2)==3")
    assert set(files) == {"solution.py", "main.py"}
    assert files["main.py"].startswith("from solution import *")
    assert "__main__" in files["solution.py"]


def test_java_strips_public_and_package():
    code = "package a.b;\nimport java.util.*;\npublic final class Solution {\n    public static int f() { return 1; }\n}\n" \
           "public interface Shape {}\n"
    src = assemble("java", code, "public class Main { public static void main(String[] a) {} }")["Solution.java"]
    assert "package" not in src
    assert "public final class" not in src and "final class Solution" in src
    assert "interface Shape" in src and "public interface" not in src
    assert "public static int f()" in src


def test_c_renames_user_main():
    src = assemble("c", "int main(void) { return 0; }", "int main(void) { return 0; }")["main.c"]
    assert src.startswith("#define main ilma_user_main\n")
    assert src.index("#undef main") < src.rindex("int main(void)")


def test_go_adds_package_when_missing():
    files = assemble("go", "func add(a, b int) int { return a + b }", "package main")
    assert files["main.go"].startswith("package main\n")
    assert "main_test.go" in files


def test_unknown_language_raises():
    with pytest.raises(KeyError):
        assemble("kotlin", "", "")


def test_every_runner_has_a_harness():
    for lang in RUNNERS:
        assert assemble(lang, "x", "y"), lang


def test_backend_rejects_path_names(monkeypatch):
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    local = B.LocalBackend(SandboxConfig(backend="local"))
    for bad in ("../x", "a/b", ""):
        with pytest.raises(ValueError):
            local.run(RUNNERS["python"], {bad: ""})


@pytest.mark.parametrize("lang", sorted(CHAT_CASES))
def test_chat_answer_passes(monkeypatch, lang):
    tool = RUNNERS[lang].command.split()[0]
    if not shutil.which(tool):
        pytest.skip(f"{tool} not installed here")
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    code = extract_code(CHAT_CASES[lang], lang)
    assert code is not None
    r = B.LocalBackend(SandboxConfig(backend="local", timeout_s=10)).run(RUNNERS[lang], assemble(lang, code, CASES[lang][1]))
    assert r.status == "pass", r.stdout + r.stderr


DOCKER = os.getenv("ILMA_DOCKER_TESTS") == "1"


@pytest.mark.skipif(not DOCKER, reason="set ILMA_DOCKER_TESTS=1 (needs Docker and pulled images)")
@pytest.mark.parametrize("lang", sorted(CHAT_CASES))
def test_chat_answer_passes_docker(lang):
    code = extract_code(CHAT_CASES[lang], lang)
    r = B.DockerBackend(SandboxConfig()).run(RUNNERS[lang], assemble(lang, code, CASES[lang][1]))
    assert r.status == "pass", r.stdout + r.stderr
