import os
import shutil

import pytest

from finetune.config import SandboxConfig
from finetune.eval.bench import BenchProblem
from finetune.eval.program import completion, eval_messages, program_tests
from finetune.sandbox import backend as B
from finetune.sandbox.harness import assemble_whole, run_whole
from finetune.sandbox.runners import RUNNERS

from .eval_cases import CASES, PY_BODY, PY_FULL, PY_PROMPT, PY_TESTS, PY_WRONG


def problem(lang, prompt, tests, stops=(), entry=None):
    return BenchProblem(id=f"b:0", bench="b", language=lang, prompt=prompt, tests=tests, entry_point=entry,
                        reference=None, stop_tokens=list(stops))


PY = problem("python", PY_PROMPT, PY_TESTS, entry="add")


def local(monkeypatch, lang):
    tool = RUNNERS[lang].command.split()[0]
    if not shutil.which(tool):
        pytest.skip(f"{tool} not installed here")
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    return B.LocalBackend(SandboxConfig(backend="local", timeout_s=30))


def grade(backend, p, response):
    program = completion(p, response)
    assert program is not None
    return run_whole(backend, RUNNERS[p.language], program, program_tests(p))


def test_assemble_whole_files():
    java = assemble_whole("java", "class Problem {", "}")
    assert set(java) == {"Problem.java", "Main.java"} and "Problem.main(args)" in java["Main.java"]
    go = assemble_whole("go", "package add_test\n\nfunc add() {", "}")
    assert set(go) == {"main_test.go"} and go["main_test.go"].startswith("package main\n")
    rs = assemble_whole("rust", "fn add() {", "}\nfn main() {}")
    assert set(rs) == {"main.rs"} and rs["main.rs"].rstrip().endswith("fn ilma_whole() { main() }")
    py = assemble_whole("python", "x = 1", "assert x", marker="M-1")
    assert set(py) == {"main.py"} and py["main.py"].rstrip().endswith('print("M-1")')
    cs = assemble_whole("c#", "class Problem {", "}")
    assert set(cs) == {"Program.cs", "IlmaTests.cs"} and "Problem.Main(args)" in cs["IlmaTests.cs"]
    assert assemble_whole("php", "function f() {", "}")["main.php"].startswith("<?php")


def test_java_and_swift_keep_asserts():
    assert "java -ea" in RUNNERS["java"].command
    assert "-Onone" in RUNNERS["swift"].command and " -O " not in RUNNERS["swift"].command


def test_program_tests_calls_check():
    assert program_tests(PY).rstrip().endswith("check(add)")
    mbpp = problem("python", '"""Write add."""\n', "assert add(1, 2) == 3")
    assert program_tests(mbpp) == "assert add(1, 2) == 3"


def test_messages_name_language():
    msgs = eval_messages(problem("c++", "long add() {", "}"), "You are Ilma.")
    assert msgs[0] == {"role": "system", "content": "You are Ilma."}
    assert "C++" in msgs[1]["content"] and "```cpp" in msgs[1]["content"] and "long add() {" in msgs[1]["content"]


def test_completion_no_code_is_none():
    assert completion(PY, "I cannot help with that.") is None


def test_completion_python_full_function_and_body(monkeypatch):
    b = local(monkeypatch, "python")
    assert grade(b, PY, PY_FULL).status == "pass"
    assert grade(b, PY, PY_BODY).status == "pass"
    assert grade(b, PY, PY_WRONG).status == "fail"


@pytest.mark.parametrize("lang", sorted(CASES))
def test_completion_cases_local(monkeypatch, lang):
    b = local(monkeypatch, lang)
    prompt, tests, stops, right, wrong = CASES[lang]
    p = problem(lang, prompt, tests, stops)
    r = grade(b, p, right)
    assert r.status == "pass", completion(p, right) + "\n---\n" + r.stdout + r.stderr
    assert grade(b, p, wrong).status == "fail"


DOCKER = os.getenv("ILMA_DOCKER_TESTS") == "1"


@pytest.mark.skipif(not DOCKER, reason="set ILMA_DOCKER_TESTS=1 (needs Docker and pulled images)")
@pytest.mark.parametrize("lang", sorted(CASES))
def test_completion_cases_docker(lang):
    b = B.DockerBackend(SandboxConfig())
    prompt, tests, stops, right, wrong = CASES[lang]
    p = problem(lang, prompt, tests, stops)
    assert grade(b, p, right).status == "pass"
    assert grade(b, p, wrong).status == "fail"


MBPP_TESTS = "assert add(1, 2) == 3\nassert add(5, 7) == 12\n"


@pytest.mark.parametrize("prompt", [
    "Write a function to add two numbers.\nassert add(1, 2) == 3\n",  # শুধু লেখা প্রশ্ন, কোড না
    '"""\nWrite a function to add two numbers.\nassert add(1, 2) == 3\n"""\n',  # docstring আকারে
])
def test_completion_python_without_entry_point(monkeypatch, prompt):
    # MBPP+-এ entry_point নেই, prompt প্রশ্নের লেখা: উত্তরের কোডই পুরো প্রোগ্রাম
    from finetune.eval.program import reference_program
    b = local(monkeypatch, "python")
    p = problem("python", prompt, MBPP_TESTS)
    assert grade(b, p, PY_FULL).status == "pass"
    assert grade(b, p, PY_WRONG).status == "fail"
    ref = BenchProblem(**{**p.__dict__, "reference": "def add(a, b):\n    return a + b\n"})
    assert run_whole(b, RUNNERS["python"], reference_program(ref), MBPP_TESTS).status == "pass"
