"""benchmark-এর প্রশ্ন মডেলকে কীভাবে দেওয়া হয়, আর চ্যাট উত্তর থেকে পুরো প্রোগ্রাম কীভাবে বানানো হয়।

benchmark-এর prompt function-এর মাথা পর্যন্ত থাকে, আর test ধরে নেয় prompt + completion + test এক ফাইল।
চ্যাট মডেল সাধারণত পুরো function আবার লেখে, তাই উত্তর থেকে prompt-এর শেষ লাইনের (function-এর মাথা)
পরের অংশটুকু নেওয়া হয়। `{` দিয়ে খোলা function হলে বন্ধনী গুনে function-এর শেষ পর্যন্ত, নইলে stop token পর্যন্ত।
"""

from __future__ import annotations

import re

from finetune.eval.bench import BenchProblem
from finetune.sandbox.harness import DISPLAY_NAMES, fence_tag
from finetune.sandbox.program import extract_code

_WS = re.compile(r"\s+")


def eval_messages(problem: BenchProblem, system_prompt: str) -> list[dict]:
    lang = problem.language
    name = DISPLAY_NAMES.get(lang, lang)
    tag = fence_tag(lang)
    user = (f"Complete the following {name} function. Keep its name and signature exactly. "
            f"Return the whole function in one ```{tag} code block, without tests, examples or a main function.\n\n"
            f"```{tag}\n{problem.prompt.rstrip()}\n```")
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}]


def program_tests(problem: BenchProblem) -> str:
    """প্রোগ্রামের শেষে যা যায়: test, আর HumanEval ধাঁচে `check(entry_point)`।"""
    tests = problem.tests
    if problem.entry_point and re.search(r"^def check\(", tests, re.M) and not re.search(r"^check\(", tests, re.M):
        tests = tests.rstrip() + f"\n\ncheck({problem.entry_point})\n"
    return tests


def _norm(line: str) -> str:
    return _WS.sub("", line).rstrip("{")


def _cut_at_close(text: str) -> int | None:
    """function-এর নিজের বন্ধ `}`-এর জায়গা (খোলা অবস্থা থেকে শুরু), string আর // মন্তব্য বাদ দিয়ে।"""
    depth, i, n = 0, 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'`":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            i = j + 1
            continue
        if text.startswith("//", i):
            nl = text.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth < 0:
                return i
        i += 1
    return None


def _cut_at_stop(text: str, stops: list[str]) -> str:
    hits = [text.find(s) for s in stops if s and text.find(s) >= 0]
    return text[:min(hits)] if hits else text


def _python_program(problem: BenchProblem, code: str) -> str:
    if problem.entry_point is None:
        # MBPP+-এর মতো: prompt শুধু প্রশ্নের লেখা (কোড না-ও হতে পারে), তাই উত্তরের কোডই পুরো প্রোগ্রাম
        return code.strip("\n") + "\n"
    prompt = problem.prompt
    defines = re.search(rf"^\s*def\s+{re.escape(problem.entry_point)}\s*\(", code, re.M)
    # prompt-এর docstring-ওয়ালা function নিজেই সম্পূর্ণ, পরে লেখা একই নামের function সেটাকে বদলে দেয়
    return prompt.rstrip("\n") + ("\n\n\n" + code.strip("\n") if defines else "\n" + code.rstrip()) + "\n"


def reference_program(problem: BenchProblem) -> str | None:
    """benchmark-এর নিজের সমাধান দিয়ে প্রোগ্রাম (test ছাড়া); সমাধান না থাকলে None।"""
    if not problem.reference:
        return None
    if problem.language == "python":
        return _python_program(problem, problem.reference)
    return problem.prompt.rstrip("\n") + "\n" + problem.reference.strip("\n") + "\n"


_PREAMBLE = re.compile(r"^\s*(#include|import\b|use\s|using\s|require\b|package\s|<\?php)")
# এই ভাষাগুলোতে function-এর বাইরে (আগে) helper function আর import রাখা যায়; Java/C#-এ সব class-এর ভেতরে
_PREFIX_LANGS = {"c++", "go", "rust", "javascript", "typescript", "php", "swift"}
_SKIP_START = ("return", "print", "console.", "echo", "fmt.", "std::cout", "cout", "assert", "let ", "var ", "const ")


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _find_by_name(header: str, lines: list[str]) -> int | None:
    """header হুবহু না মিললে function-এর নাম দিয়ে তার সংজ্ঞার লাইন (ডাকার লাইন না)।"""
    m = re.search(r"(\w+)\s*\(", header)
    if not m:
        return None
    pat = re.compile(rf"\b{re.escape(m.group(1))}\s*\(")
    for i, ln in enumerate(lines):
        st = ln.strip()
        if not pat.search(st) or st.startswith(_SKIP_START) or st.endswith(";"):
            continue
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if st.endswith("{") or nxt.startswith("{"):
            return i
    return None


def _go_imports(lines: list[str]) -> tuple[list[str], list[str]]:
    """(import path, বাকি লাইন)।"""
    paths, other, block = [], [], False
    for ln in lines:
        st = ln.strip()
        if block:
            if st == ")":
                block = False
            elif st:
                paths += re.findall(r'"([^"]+)"', st)
            continue
        if st.startswith("import ("):
            block = True
        elif st.startswith("import "):
            paths += re.findall(r'"([^"]+)"', st)
        else:
            other.append(ln)
    return paths, other


def _with_prefix(language: str, prompt: str, before: list[str], rest: str) -> str:
    """উত্তরে function-এর আগে যা ছিল (helper, import), prompt-এ নেই এমনগুলো prompt-এর import-এর পরে বসানো।"""
    if language not in _PREFIX_LANGS:
        return prompt
    p_lines = prompt.rstrip("\n").split("\n")
    seen = {_norm(ln) for ln in p_lines if ln.strip()}
    imports: list[str] = []
    if language == "go":
        paths, before = _go_imports(before)
        have = set(re.findall(r'"([^"]+)"', prompt))
        body = "\n".join(before) + "\n" + rest
        # Go-তে অব্যবহৃত import compile error, তাই শুধু যেগুলো রাখা কোডে ব্যবহার হয়
        imports = [f'import "{q}"' for q in dict.fromkeys(paths)
                   if q not in have and re.search(rf"\b{re.escape(q.rsplit('/', 1)[-1])}\.", body)]
    kept = [ln for ln in before
            if not (ln.strip() and _norm(ln) in seen) and not ln.lstrip().startswith("package ")
            and ln.strip() != "<?php"]
    extra = "\n".join(imports + kept).strip("\n")
    if not extra:
        return prompt
    last, block = -1, False
    for i, ln in enumerate(p_lines):
        st = ln.strip()
        if block:
            if st == ")":
                last, block = i, False
        elif st.startswith("import ("):
            block = True
        elif _PREAMBLE.match(ln):
            last = i
    return "\n".join(p_lines[: last + 1] + [extra, ""] + p_lines[last + 1:]) + "\n"


def _cut_at_end(text: str, stops: list[str]) -> str:
    """`end`-এ বন্ধ হওয়া ভাষা (Ruby, Julia, Lua): বাম কিনারার প্রথম `end` পর্যন্ত। না পেলে stop token-এ,
    কিন্তু "\n\n" বাদ দিয়ে, কারণ function-এর ভেতরের ফাঁকা লাইনেই সেটা উত্তর অর্ধেক কেটে দিত।"""
    m = re.search(r"^end\b[^\n]*", text, re.M)
    if m:
        return text[:m.end()]
    return _cut_at_stop(text, [s for s in stops if s.strip()])


def completion(problem: BenchProblem, response: str | None) -> str | None:
    """উত্তর থেকে test ছাড়া পুরো প্রোগ্রাম; কোড না থাকলে None।"""
    if not response:
        return None
    code = extract_code(response, problem.language)
    if code is None:
        return None
    prompt = problem.prompt
    if problem.language == "python":
        return _python_program(problem, code)

    header = next((ln for ln in reversed(prompt.splitlines()) if ln.strip()), "")
    lines = code.splitlines()
    found = next((i for i, ln in enumerate(lines) if _norm(ln) and _norm(ln) == _norm(header)), None)
    if found is None:
        found = _find_by_name(header, lines)
        if found is not None:
            # signature একটু আলাদা (যেমন parameter-এর নাম): prompt-এর header-এর জায়গায় মডেলেরটা
            own = lines[found].rstrip()
            if header.rstrip().endswith("{") and not own.endswith("{"):
                own += " {"
            cut = prompt.rstrip("\n").rfind("\n")
            prompt = prompt[:cut + 1] + _indent(header) + own.lstrip() + "\n"
            header = own
    rest = "\n".join(lines[found + 1:]) if found is not None else code
    if found is not None and header.rstrip().endswith("{") and not lines[found].rstrip().endswith("{"):
        # মডেল `{` পরের লাইনে লিখেছে; prompt-এ সেটা আগেই আছে
        stripped = rest.lstrip()
        if stripped.startswith("{"):
            rest = stripped[1:]
    if prompt.count("{") > prompt.count("}"):
        close = _cut_at_close(rest)
        if close is not None:
            # test নিজেই `}` দিয়ে শুরু হলে function বন্ধ করে test, নইলে completion-কেই বন্ধ করতে হয়
            rest = rest[:close] if problem.tests.lstrip().startswith("}") else rest[:close + 1]
    else:
        rest = _cut_at_end(rest, problem.stop_tokens)
    if found is not None and found > 0:
        prompt = _with_prefix(problem.language, prompt, lines[:found], rest)
    return prompt.rstrip("\n") + "\n" + rest.strip("\n") + "\n"
