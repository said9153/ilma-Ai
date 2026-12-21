"""মডেলের উত্তর আর test কীভাবে ফাইলে সাজানো হবে, ভাষা অনুযায়ী।

চ্যাট মডেল প্রায়ই পুরো class লেখে, নিজের main দেয়, উদাহরণ চালায়। শুধু পরপর জুড়ে দিলে
ঠিক কোডও compile-এ আটকে "fail" হতো, আর DPO ভুল শিখত। তাই যেখানে দরকার উত্তর আর test আলাদা ফাইলে থাকে,
বা মডেলের main-এর নাম বদলে দেওয়া হয়, যাতে বিচার হয় শুধু কোড ঠিক কি না তা দিয়ে।
"""

from __future__ import annotations

import dataclasses
import re
import secrets

from finetune.sandbox.runners import RUNNERS, Runner

# একটা ফাইলেই কোড + test, কারণ এসব ভাষায় উপরের স্তরের কোড শুধু চলে যায়, main-এর ঝামেলা নেই
_APPEND = {"javascript": "main.js", "typescript": "main.ts", "ruby": "main.rb", "perl": "main.pl",
           "r": "main.r", "julia": "main.jl", "swift": "main.swift", "shell": "main.sh"}

_JAVA_PUBLIC = re.compile(r"^public\s+((?:final|abstract|sealed)\s+)?(class|interface|enum|record)\b", re.M)
_JAVA_PACKAGE = re.compile(r"^\s*package\s+[\w.]+\s*;\s*$", re.M)
_GO_PACKAGE = re.compile(r"^\s*package\s+\w+", re.M)


def _join(code: str, tests: str) -> str:
    return code.rstrip() + "\n\n" + tests.strip() + "\n"


def _php(code: str) -> str:
    code = code.strip()
    if code.endswith("?>"):
        code = code[:-2].rstrip()
    if not code.startswith("<?php"):
        code = "<?php\n" + code
    return code


# test শেষ হলে এই লাইন একটা নতুন চিহ্ন print করে। এসব ভাষায় উত্তরের উপরের স্তরের কোড test-এর আগে চলে,
# তাই উত্তর `exit 0` দিয়ে test না চালিয়েই বেরিয়ে গেলেও exit code 0 হতো; চিহ্ন না থাকলে তা pass না।
# বাকি ভাষায় test নিজেই main (বা test runner), উত্তরের কোড আগে চলে না, তাই চিহ্ন লাগে না।
_MARKER_LINE = {"python": 'print("{m}")', "javascript": 'console.log("{m}");', "typescript": 'console.log("{m}");',
                "ruby": 'puts "{m}"', "perl": 'print "{m}\\n";', "r": 'cat("{m}\\n")', "julia": 'println("{m}")',
                "swift": 'print("{m}")', "shell": 'echo "{m}"', "php": 'echo "{m}\\n";'}


def needs_marker(language: str) -> bool:
    return language in _MARKER_LINE


def assemble(language: str, code: str, tests: str, marker: str | None = None) -> dict[str, str]:
    """চালানোর ফাইলগুলো: নাম → লেখা। runner নেই এমন ভাষায় KeyError।
    marker দিলে (যেসব ভাষায় লাগে) test-এর পরে সেটা print করার লাইন যোগ হয়।"""
    if language not in RUNNERS:
        raise KeyError(language)
    if marker and language in _MARKER_LINE:
        tests = tests.rstrip() + "\n" + _MARKER_LINE[language].format(m=marker)
    if language in _APPEND:
        return {_APPEND[language]: _join(code, tests)}
    if language == "python":
        # আলাদা ফাইল: উত্তরের `if __name__ == "__main__":` অংশ (যেমন input() পড়া) চলে না
        return {"solution.py": code.rstrip() + "\n", "main.py": "from solution import *\n\n" + tests.strip() + "\n"}
    if language == "php":
        return {"main.php": _join(_php(code), tests)}
    if language == "java":
        # Solution.java-তে public class থাকলে নামের সাথে ফাইলের নাম মিলতে হতো; package থাকলে Main খুঁজে পেত না
        src = _JAVA_PUBLIC.sub(r"\1\2", _JAVA_PACKAGE.sub("", code))
        return {"Solution.java": src.strip() + "\n", "Main.java": tests.strip() + "\n"}
    if language in ("c", "c++"):
        name = "main.c" if language == "c" else "main.cpp"
        # মডেলের main-এর নাম বদলে যায়; test-এর main-টাই আসল
        return {name: "#define main ilma_user_main\n" + code.strip() + "\n#undef main\n\n" + tests.strip() + "\n"}
    if language == "c#":
        return {"Solution.cs": code.strip() + "\n", "IlmaTests.cs": tests.strip() + "\n"}
    if language == "go":
        src = code.strip()
        if not _GO_PACKAGE.search(src):
            src = "package main\n\n" + src
        return {"main.go": src + "\n", "main_test.go": tests.strip() + "\n"}
    if language == "rust":
        return {"main.rs": code.rstrip() + "\n\n#[cfg(test)]\nmod ilma_tests {\n    use super::*;\n" + tests.rstrip()
                + "\n}\n"}
    if language == "dart":
        return {"solution.dart": code.strip() + "\n", "main.dart": "import 'solution.dart' hide main;\n\n" + tests.strip() + "\n"}
    raise KeyError(language)


_WHOLE_FILE = {**_APPEND, "python": "main.py", "php": "main.php", "c": "main.c", "c++": "main.cpp", "dart": "main.dart",
               "rust": "main.rs", "go": "main_test.go", "java": "Problem.java", "c#": "Program.cs"}


def assemble_whole(language: str, program: str, tests: str, marker: str | None = None) -> dict[str, str]:
    """benchmark-এর পুরো প্রোগ্রাম (prompt + উত্তর + test) এক ফাইলে, এখনকার runner command যেভাবে চালায়।
    MultiPL-E-র test একই class/ফাইলের ভেতর থেকে function ডাকে, তাই আলাদা ফাইলে ভাগ করা যায় না।"""
    if language not in RUNNERS:
        raise KeyError(language)
    if marker and language in _MARKER_LINE:
        tests = tests.rstrip() + "\n" + _MARKER_LINE[language].format(m=marker)
    text = program.rstrip("\n") + "\n" + tests.strip("\n") + "\n"
    if language == "php":
        text = _php(text) + "\n"
    if language == "go":
        # MultiPL-E-র `package xxx_test`; go test-এর জন্য main package-ই যথেষ্ট
        text = _GO_PACKAGE.sub("package main", text, count=1) if _GO_PACKAGE.search(text) else "package main\n\n" + text
    files = {_WHOLE_FILE[language]: text}
    if language == "rust":
        # runner `--test` দিয়ে build করে, তাই প্রোগ্রামের main-কে একটা test থেকে ডাকা হয়
        files["main.rs"] = text + "\n#[test]\nfn ilma_whole() { main() }\n"
    elif language == "java":
        files["Main.java"] = ("public class Main {\n    public static void main(String[] args) throws Exception {\n"
                              "        Problem.main(args);\n    }\n}\n")
    elif language == "c#":
        files["IlmaTests.cs"] = "class IlmaTests {\n    static void Main(string[] args) {\n        Problem.Main(args);\n    }\n}\n"
    return files


def run_whole(backend, runner: Runner, program: str, tests: str):
    """run_tests-এর মতোই, তবে পুরো প্রোগ্রাম এক ফাইলে।"""
    marker = f"ILMA-TESTS-DONE-{secrets.token_hex(8)}"
    result = backend.run(runner, assemble_whole(runner.language, program, tests, marker))
    if result.status == "pass" and needs_marker(runner.language) and marker not in result.stdout:
        return dataclasses.replace(result, status="fail")
    return result


def run_tests(backend, runner: Runner, code: str, tests: str):
    """উত্তর আর test একসাথে চালিয়ে RunResult। exit 0 হলেও test শেষের চিহ্ন না এলে "fail"।"""
    marker = f"ILMA-TESTS-DONE-{secrets.token_hex(8)}"
    result = backend.run(runner, assemble(runner.language, code, tests, marker))
    if result.status == "pass" and needs_marker(runner.language) and marker not in result.stdout:
        return dataclasses.replace(result, status="fail")
    return result


# খালি test: শুধু দেখা যে কোড compile হয় আর চলে (উপরের স্তরে crash বা exit না করে)
NOOP_TESTS = {"java": "public class Main {\n    public static void main(String[] args) {}\n}",
              "c": "int main(void) { return 0; }", "c++": "int main() { return 0; }",
              "c#": "class IlmaTests {\n    static void Main() {}\n}", "go": "package main",
              "dart": "void main() {}"}


def noop_tests(language: str) -> str:
    return NOOP_TESTS.get(language, "")


# মানুষের কাছে ভাষার নাম, আর কোড ব্লকে কোন tag লেখা হবে
DISPLAY_NAMES = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript", "java": "Java", "c": "C",
                 "c++": "C++", "c#": "C#", "go": "Go", "rust": "Rust", "php": "PHP", "ruby": "Ruby", "shell": "Bash",
                 "perl": "Perl", "r": "R", "julia": "Julia", "swift": "Swift", "dart": "Dart"}
FENCE_TAGS = {"c++": "cpp", "c#": "csharp", "shell": "bash"}


def fence_tag(language: str) -> str:
    return FENCE_TAGS.get(language, language)
