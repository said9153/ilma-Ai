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


def test_blank_line_inside_end_block(monkeypatch):
    # MultiPL-E-এর "\n\n" stop token function-এর ভেতরের ফাঁকা লাইনে কেটে দিত
    prompt, tests, stops, _, _ = CASES["ruby"]
    p = problem("ruby", prompt, tests, stops)
    right = "```ruby\ndef add(a, b)\n  s = a\n\n  s += b\n  s\nend\n\nputs add(1, 2)\n```"
    wrong = "```ruby\ndef add(a, b)\n  s = a\n\n  s\nend\n```"
    program = completion(p, right)
    assert "s += b" in program and program.rstrip().endswith("end") and "puts" not in program
    jl = problem("julia", "\"\"\"Return the sum.\"\"\"\nfunction add(a::Int64, b::Int64)::Int64\n",
                 "using Test\n@testset begin\n@test add(1, 2) == 3\nend\n", ["\nfunction", "\nmacro", "\n\n"])
    jl_program = completion(jl, "```julia\nfunction add(a::Int64, b::Int64)::Int64\n    s = a\n\n    s + b\nend\n```")
    assert "s + b" in jl_program and jl_program.rstrip().endswith("end")
    if shutil.which("ruby"):
        b = local(monkeypatch, "ruby")
        assert grade(b, p, right).status == "pass"
        assert grade(b, p, wrong).status == "fail"


# চ্যাট উত্তরে প্রায়ই থাকে: আগে helper function, বাড়তি import, বা একটু আলাদা signature
SHAPES = {
    "c++": "```cpp\n#include <bits/stdc++.h>\n#include <vector>\nusing namespace std;\n\nlong helper(long x) {\n    return x;\n}\n\n"
           "long add(long a, long b) {\n    return helper(a) + b;\n}\n\nint main() {\n    return 0;\n}\n```",
    "go": "```go\npackage main\n\nimport (\n\t\"fmt\"\n\t\"os\"\n\t\"strconv\"\n)\n\nfunc add(a int, b int) int {\n"
          "\ts, _ := strconv.Atoi(strconv.Itoa(a + b))\n\treturn s\n}\n\nfunc main() {\n\tfmt.Println(add(1, 2))\n\tos.Exit(0)\n}\n```",
    "rust": "```rust\nuse std::collections::HashMap;\n\nfn twice(x: isize) -> isize {\n    let mut m: HashMap<isize, isize> = HashMap::new();\n"
            "    m.insert(x, x);\n    m[&x]\n}\n\nfn add(a: isize, b: isize) -> isize {\n    twice(a) + b\n}\n```",
    "javascript": "```javascript\nconst util = require('node:util');\n\nfunction helper(x) {\n  return x;\n}\n\n"
                  "function add(a, b) {\n  return helper(a) + b;\n}\n```",
}
RENAMED = {
    "c++": "```cpp\nlong add(long x, long y)\n{\n    return x + y;\n}\n```",
    "go": "```go\nfunc add(x, y int) int {\n\treturn x + y\n}\n```",
    "rust": "```rust\npub fn add(x: isize, y: isize) -> isize {\n    x + y\n}\n```",
}


@pytest.mark.parametrize("lang", sorted(SHAPES))
def test_helpers_and_imports_kept(monkeypatch, lang):
    b = local(monkeypatch, lang)
    prompt, tests, stops, _, _ = CASES[lang]
    p = problem(lang, prompt, tests, stops)
    r = grade(b, p, SHAPES[lang])
    assert r.status == "pass", completion(p, SHAPES[lang]) + "\n---\n" + r.stdout + r.stderr


@pytest.mark.parametrize("lang", sorted(RENAMED))
def test_renamed_parameters_pass(monkeypatch, lang):
    b = local(monkeypatch, lang)
    prompt, tests, stops, _, _ = CASES[lang]
    p = problem(lang, prompt, tests, stops)
    r = grade(b, p, RENAMED[lang])
    assert r.status == "pass", completion(p, RENAMED[lang]) + "\n---\n" + r.stdout + r.stderr
