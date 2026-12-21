"""একটা Python সমস্যা বড় মডেল দিয়ে অন্য ভাষায় অনুবাদ, আর sandbox-এ চালিয়ে যাচাই।

রাখা হয় শুধু তখন, যখন অনুবাদ করা সঠিক সমাধান test পাস করে আর ইচ্ছে করে ভুল করা সমাধান fail করে।
দ্বিতীয় শর্তটা না থাকলে এমন test ঢুকে যেত যা কখনো fail করে না, তখন সব উত্তরই "ভালো" দেখাত।
"""

from __future__ import annotations

import re

from finetune.data.quality import extract_code_blocks
from finetune.problems.schema import Problem
from finetune.sandbox.backend import Backend
from finetune.sandbox.harness import DISPLAY_NAMES, fence_tag, noop_tests, run_tests
from finetune.sandbox.runners import RUNNERS

SECTIONS = ("task", "signature", "tests", "solution", "wrong")

# harness.py যেভাবে ফাইল সাজায়, test সেভাবেই লিখতে হবে
TEST_RULES = {
    "javascript": "The tests are top-level JavaScript statements placed after the solution; throw an Error on a wrong answer.",
    "typescript": "The tests are top-level TypeScript statements placed after the solution; throw an Error on a wrong answer.",
    "java": "Put the solution as static method(s) inside `class Solution`. The tests are a separate file: "
            "`public class Main` with `public static void main(String[] args)` that calls `Solution.<method>(...)` "
            "and calls `System.exit(1)` on a wrong answer.",
    "c": "The tests are appended after the solution: an `int main(void)` that returns 1 on a wrong answer "
         "(it may #include headers).",
    "c++": "The tests are appended after the solution: an `int main()` that returns 1 on a wrong answer "
           "(it may #include headers).",
    "c#": "Put the solution as static method(s) inside `class Solution` (no namespace). The tests are a separate file: "
          "`class IlmaTests` with `static void Main()` that calls `Solution.<Method>(...)` and calls "
          "`System.Environment.Exit(1)` on a wrong answer.",
    "go": "The solution is in `package main`. The tests are a separate file `main_test.go`: `package main`, "
          "`import \"testing\"`, and `func TestIlma(t *testing.T)` that calls `t.Fatal` on a wrong answer.",
    "rust": "The tests are one or more `#[test] fn` functions using `assert_eq!`/`assert!`. Do not write `mod` or "
            "`use super::*`; they are placed inside a test module that already has it.",
    "php": "The solution starts with `<?php`. The tests are PHP statements appended after it (no `<?php` tag); "
           "call `exit(1)` on a wrong answer.",
    "ruby": "The tests are Ruby statements appended after the solution; `exit 1` on a wrong answer.",
    "shell": "Write the solution as a Bash function. The tests are Bash lines appended after it that `exit 1` on a "
             "wrong answer.",
    "perl": "The tests are Perl statements appended after the solution; `exit 1` on a wrong answer.",
    "r": "The tests are R statements appended after the solution; `quit(status = 1)` on a wrong answer.",
    "julia": "The tests are appended after the solution: `using Test` and `@test` checks.",
    "swift": "The tests are top-level Swift statements appended after the solution; use `precondition(...)`.",
    "dart": "The solution is a separate library file. The tests are a separate file with `void main()` that throws "
            "an Exception on a wrong answer; it can call the solution's top-level functions directly.",
}

TRANSLATE_PROMPT = """Translate this Python programming problem into {name}.

Python problem:
{prompt}

Python tests:
```python
{tests}
```

Python reference solution:
```python
{reference}
```

{rules}

Answer with exactly these five sections, each heading followed by one fenced code block (the task as plain text):

### task
The problem statement rewritten for {name} (do not mention Python).

### signature
```{tag}
the {name} function signature (one or two lines)
```

### tests
```{tag}
{name} tests that check the same cases and exit non-zero on a wrong answer
```

### solution
```{tag}
a correct {name} solution that passes the tests
```

### wrong
```{tag}
a plausible but WRONG {name} solution (a logic bug, not a syntax error) that the tests must catch
```
"""

_HEADING = re.compile(r"^###\s*(task|signature|tests|solution|wrong)\s*$", re.M | re.I)


def translation_messages(problem: Problem, language: str) -> list[dict]:
    text = TRANSLATE_PROMPT.format(name=DISPLAY_NAMES[language], tag=fence_tag(language), prompt=problem.prompt,
                                   tests=problem.tests, reference=problem.reference or "(none)",
                                   rules=TEST_RULES[language])
    return [{"role": "user", "content": text}]


def parse_translation(reply: str) -> dict[str, str] | None:
    """পাঁচটা অংশ; কোনোটা না থাকলে বা খালি হলে None।"""
    marks = list(_HEADING.finditer(reply))
    parts: dict[str, str] = {}
    for i, m in enumerate(marks):
        name = m.group(1).lower()
        if name in parts:
            continue
        body = reply[m.end():marks[i + 1].start() if i + 1 < len(marks) else len(reply)]
        blocks = extract_code_blocks(body)
        text = blocks[0][1] if blocks else body
        text = text.strip()
        if text:
            parts[name] = text
    return parts if all(s in parts for s in SECTIONS) else None


def check_translation(problem: Problem, language: str, parts: dict[str, str], backend: Backend) -> str | None:
    """গ্রহণ করলে None, না হলে কারণ। "sandbox_error" মানে Docker-এর সমস্যা, অনুবাদের দোষ না: আবার চেষ্টা করা যায়।"""
    runner = RUNNERS[language]
    ref = run_tests(backend, runner, parts["solution"], parts["tests"])
    if ref.status == "error":
        return "sandbox_error"
    if ref.status != "pass":
        return "reference_failed"
    wrong = run_tests(backend, runner, parts["wrong"], parts["tests"])
    if wrong.status == "error":
        return "sandbox_error"
    if wrong.status == "pass":
        return "wrong_passed"
    if wrong.status != "fail":
        return "wrong_not_fail"
    # ভুল সমাধান compile না হলে বা চালাতেই crash করলে "fail" প্রমাণ করে না যে test কিছু যাচাই করে
    alone = run_tests(backend, runner, parts["wrong"], noop_tests(language))
    if alone.status == "error":
        return "sandbox_error"
    if alone.status != "pass":
        return "wrong_broken"
    return None
