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


# ভুল উত্তর যদি test চলার আগেই exit 0 দিয়ে বেরিয়ে যায়, তা pass হওয়া চলবে না (review I1)
EARLY_EXIT = {
    "python": "import sys\ndef add(a, b):\n    return a - b\nsys.exit(0)",
    "shell": "add() { echo $(( $1 - $2 )); }\nexit 0",
    "javascript": "function add(a, b) { return a - b; }\nprocess.exit(0);",
    "ruby": "def add(a, b)\n  a - b\nend\nexit 0",
    "perl": "sub add { my ($x, $y) = @_; return $x - $y; }\nexit 0;",
    "php": "<?php\nfunction add($a, $b) { return $a - $b; }\nexit(0);",
}


def _local_or_skip(monkeypatch, lang):
    tool = RUNNERS[lang].command.split()[0]
    if not shutil.which(tool):
        pytest.skip(f"{tool} not installed here")
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    return B.LocalBackend(SandboxConfig(backend="local", timeout_s=20))


@pytest.mark.parametrize("lang", sorted(EARLY_EXIT))
def test_early_exit_answer_fails(monkeypatch, lang):
    from finetune.sandbox.harness import run_tests
    local = _local_or_skip(monkeypatch, lang)
    r = run_tests(local, RUNNERS[lang], EARLY_EXIT[lang], CASES[lang][1])
    assert r.status == "fail", r.stdout + r.stderr


@pytest.mark.parametrize("lang", sorted(CASES))
def test_run_tests_grades_cases(monkeypatch, lang):
    from finetune.sandbox.harness import run_tests
    local = _local_or_skip(monkeypatch, lang)
    code, good, bad = CASES[lang]
    assert run_tests(local, RUNNERS[lang], code, good).status == "pass"
    assert run_tests(local, RUNNERS[lang], code, bad).status == "fail"


def test_marker_is_new_each_run():
    from finetune.sandbox.backend import RunResult
    from finetune.sandbox.harness import run_tests
    seen = []

    class Echo:
        def run(self, runner, files):
            seen.append(files["main.py"])
            return RunResult("pass", 0, "\n".join(files.values()), "", 0.01)
    for _ in range(2):
        assert run_tests(Echo(), RUNNERS["python"], "x = 1", "assert x").status == "pass"
    assert seen[0] != seen[1]


def test_pass_without_marker_is_fail():
    from finetune.sandbox.backend import RunResult
    from finetune.sandbox.harness import run_tests

    class Silent:
        def run(self, runner, files):
            return RunResult("pass", 0, "", "", 0.01)
    assert run_tests(Silent(), RUNNERS["python"], "x = 1", "assert x").status == "fail"
    # Java/C-এর মতো ভাষায় test নিজেই main, তাই marker লাগে না
    assert run_tests(Silent(), RUNNERS["java"], "class Solution {}", "public class Main {}").status == "pass"
