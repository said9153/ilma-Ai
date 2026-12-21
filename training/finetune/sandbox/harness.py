"""মডেলের উত্তর আর test কীভাবে ফাইলে সাজানো হবে, ভাষা অনুযায়ী।

চ্যাট মডেল প্রায়ই পুরো class লেখে, নিজের main দেয়, উদাহরণ চালায়। শুধু পরপর জুড়ে দিলে
ঠিক কোডও compile-এ আটকে "fail" হতো, আর DPO ভুল শিখত। তাই যেখানে দরকার উত্তর আর test আলাদা ফাইলে থাকে,
বা মডেলের main-এর নাম বদলে দেওয়া হয়, যাতে বিচার হয় শুধু কোড ঠিক কি না তা দিয়ে।
"""

from __future__ import annotations

import re

from finetune.sandbox.runners import RUNNERS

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


def assemble(language: str, code: str, tests: str) -> dict[str, str]:
    """চালানোর ফাইলগুলো: নাম → লেখা। runner নেই এমন ভাষায় KeyError।"""
    if language not in RUNNERS:
        raise KeyError(language)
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


# মানুষের কাছে ভাষার নাম, আর কোড ব্লকে কোন tag লেখা হবে
DISPLAY_NAMES = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript", "java": "Java", "c": "C",
                 "c++": "C++", "c#": "C#", "go": "Go", "rust": "Rust", "php": "PHP", "ruby": "Ruby", "shell": "Bash",
                 "perl": "Perl", "r": "R", "julia": "Julia", "swift": "Swift", "dart": "Dart"}
FENCE_TAGS = {"c++": "cpp", "c#": "csharp", "shell": "bash"}


def fence_tag(language: str) -> str:
    return FENCE_TAGS.get(language, language)
