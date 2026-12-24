import json
import shutil
from collections import Counter

import pytest

from finetune.bangla.check import bangla_ratio
from finetune.config import BANGLA_SET, ConfigError, SandboxConfig, load_config
from finetune.eval.bangla import load_bangla_set, score_bangla
from finetune.sandbox import backend as B
from finetune.sandbox.backend import RunResult
from finetune.sandbox.harness import run_tests
from finetune.sandbox.runners import RUNNERS

# প্রতিটা কোড-লেখার প্রশ্নের একটা হাতে লেখা ঠিক সমাধান: প্রশ্নের test যে ঠিক, তার প্রমাণ
REFERENCE = {
    "bn-w01": "def is_palindrome(s):\n    t = ''.join(s.lower().split())\n    return t == t[::-1]",
    "bn-w02": "def count_vowels(s):\n    return sum(c in 'aeiouAEIOU' for c in s)",
    "bn-w03": "def second_largest(nums):\n    u = sorted(set(nums))\n    return u[-2] if len(u) > 1 else None",
    "bn-w04": "def fizzbuzz(n):\n    return ['FizzBuzz' if i % 15 == 0 else 'Fizz' if i % 3 == 0 else 'Buzz' if i % 5 == 0 else str(i)"
              " for i in range(1, n + 1)]",
    "bn-w05": "def word_count(text):\n    d = {}\n    for w in text.lower().split():\n        d[w] = d.get(w, 0) + 1\n    return d",
    "bn-w06": "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n"
              "            return False\n        i += 1\n    return True",
    "bn-w07": "def flatten(items):\n    out = []\n    for x in items:\n        out.extend(flatten(x) if isinstance(x, list) else [x])\n"
              "    return out",
    "bn-w08": "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n"
              "        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n"
              "        else:\n            hi = mid - 1\n    return -1",
    "bn-w09": "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
              "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n"
              "    return out + a[i:] + b[j:]",
    "bn-w10": "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
    "bn-w11": "def anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())",
    "bn-w12": "def chunk(items, size):\n    return [items[i:i + size] for i in range(0, len(items), size)]",
    "bn-w13": "def valid_brackets(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    st = []\n    for c in s:\n"
              "        if c in '([{':\n            st.append(c)\n        elif c in pairs:\n"
              "            if not st or st.pop() != pairs[c]:\n                return False\n    return not st",
    "bn-w14": "def celsius_to_fahrenheit(c):\n    return round(c * 9 / 5 + 32, 2)",
    "bn-w15": "def unique_in_order(items):\n    out = []\n    for x in items:\n        if not out or out[-1] != x:\n"
              "            out.append(x)\n    return out",
    "bn-w16": "def digit_sum(n):\n    return sum(int(d) for d in str(abs(n)))",
    "bn-w17": "def transpose(m):\n    return [list(r) for r in zip(*m)]",
    "bn-w18": "def most_common_char(s):\n    return max(s, key=lambda c: (s.count(c), -s.index(c))) if s else ''",
    "bn-w19": "def running_sum(nums):\n    out, t = [], 0\n    for x in nums:\n        t += x\n        out.append(t)\n    return out",
    "bn-w20": "def to_bangla_digits(n):\n    return str(n).translate(str.maketrans('0123456789', '০১২৩৪৫৬৭৮৯'))",
    "bn-w21": "function capitalize(s) { return s.split(' ').map(w => w ? w[0].toUpperCase() + w.slice(1) : w).join(' '); }",
    "bn-w22": "function sumArray(nums) { return nums.reduce((a, b) => a + b, 0); }",
    "bn-w23": "function uniqueSorted(nums) { return [...new Set(nums)].sort((a, b) => a - b); }",
    "bn-w24": "function countBy(items, key) { const r = {}; for (const x of items) r[x[key]] = (r[x[key]] || 0) + 1; return r; }",
    "bn-w25": "function isLeapYear(y) { return (y % 4 === 0 && y % 100 !== 0) || y % 400 === 0; }",
    "bn-w26": "function reverseString(s) { return [...s].reverse().join(''); }",
    "bn-w27": "function maxBy(items, fn) { let best; for (const x of items) if (best === undefined || fn(x) > fn(best)) best = x;"
              " return best; }",
    "bn-w28": "function range(start, end) { const r = []; for (let i = start; i < end; i++) r.push(i); return r; }",
    "bn-w29": "function pick(obj, keys) { const r = {}; for (const k of keys) if (k in obj) r[k] = obj[k]; return r; }",
    "bn-w30": "function gcd(a, b) { while (b) { [a, b] = [b, a % b]; } return a; }",
    "bn-w31": "class Solution {\n    static int sumDigits(int n) {\n        n = Math.abs(n);\n        int s = 0;\n"
              "        while (n > 0) { s += n % 10; n /= 10; }\n        return s;\n    }\n}",
    "bn-w32": "class Solution {\n    static boolean isPalindrome(String s) {\n"
              "        return new StringBuilder(s).reverse().toString().equals(s);\n    }\n}",
    "bn-w33": "class Solution {\n    static int maxOf(int[] nums) {\n        int m = nums[0];\n        for (int x : nums) m = Math.max(m, x);\n"
              "        return m;\n    }\n}",
    "bn-w34": "class Solution {\n    static long factorial(int n) {\n        long r = 1;\n        for (int i = 2; i <= n; i++) r *= i;\n"
              "        return r;\n    }\n}",
    "bn-w35": "class Solution {\n    static String reverseWords(String s) {\n        String[] w = s.trim().split(\"\\\\s+\");\n"
              "        java.util.Collections.reverse(java.util.Arrays.asList(w));\n        return String.join(\" \", w);\n    }\n}",
    "bn-w36": "#include <vector>\nint countEven(const std::vector<int>& v) { int c = 0; for (int x : v) c += x % 2 == 0; return c; }",
    "bn-w37": "#include <string>\n#include <cctype>\nstd::string toUpper(std::string s) { for (auto& c : s) c = std::toupper(c); return s; }",
    "bn-w38": "long long power(long long b, int e) { long long r = 1; while (e) { if (e & 1) r *= b; b *= b; e >>= 1; } return r; }",
    "bn-w39": "#include <vector>\nbool isSorted(const std::vector<int>& v) { for (size_t i = 1; i < v.size(); i++) if (v[i] < v[i-1])"
              " return false; return true; }",
    "bn-w40": "int fibonacci(int n) { int a = 0, b = 1; while (n--) { int t = a + b; a = b; b = t; } return a; }",
}

BN_ANSWER = "এই function-টা সংখ্যা দুটো যোগ করে ফলাফল ফেরত দেয়। প্রথমে দুটো মান নেয়, তারপর যোগ করে।"


def test_bangla_set_is_valid():
    qs = load_bangla_set(BANGLA_SET)
    assert len(qs) == 100 and len({q.id for q in qs}) == 100
    assert Counter(q.kind for q in qs) == {"write": 40, "explain": 30, "error": 30}
    assert all(bangla_ratio(q.question) >= 0.5 for q in qs)
    assert all((q.tests is not None) == (q.kind == "write") for q in qs)
    assert {q.id for q in qs if q.kind == "write"} == set(REFERENCE)


@pytest.mark.parametrize("qid", sorted(REFERENCE))
def test_bangla_tests_pass_with_reference(monkeypatch, qid):
    q = next(q for q in load_bangla_set(BANGLA_SET) if q.id == qid)
    tool = RUNNERS[q.language].command.split()[0]
    if not shutil.which(tool):
        pytest.skip(f"{tool} not installed here")
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    r = run_tests(B.LocalBackend(SandboxConfig(backend="local", timeout_s=30)), RUNNERS[q.language], REFERENCE[qid], q.tests)
    assert r.status == "pass", r.stdout + r.stderr


def test_load_rejects_bad_rows(tmp_path):
    p = tmp_path / "s.jsonl"
    row = {"id": "a", "kind": "explain", "language": "python", "question": "কী?", "tests": None}
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate"):
        load_bangla_set(p)
    p.write_text(json.dumps({**row, "kind": "poem"}) + "\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="kind"):
        load_bangla_set(p)


SET = [
    {"id": "q1", "kind": "write", "language": "python", "question": "যোগ করুন", "tests": "assert add(1, 2) == 3"},
    {"id": "q2", "kind": "explain", "language": "python", "question": "বুঝিয়ে বলুন", "tests": None},
]


class Gen:
    def __init__(self, replies, raise_on_call=None):
        self.replies, self.calls, self.seen, self.raise_on_call = replies, 0, [], raise_on_call

    def __call__(self, conversations, n):
        self.calls += 1
        if self.raise_on_call == self.calls:
            raise RuntimeError("gpu died")
        out = []
        for conv in conversations:
            self.seen.append(conv[-1]["content"])
            out.append([self.replies[conv[-1]["content"]]])
        return out


class Backend:
    def run(self, runner, files):
        text = "\n".join(files.values())
        ok = "a + b" in text
        return RunResult("pass", 0, text, "", 0.01) if ok else RunResult("fail", 1, "", "", 0.01)


@pytest.fixture
def cfg(make_config, tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in SET), encoding="utf-8")
    return load_config(make_config(f"eval: {{bangla_set: {path}, chunk_size: 1}}"))


def test_score_counts_bangla_and_tests(cfg):
    replies = {"যোগ করুন": BN_ANSWER + "\n\n```python\ndef add(a, b):\n    return a + b\n```", "বুঝিয়ে বলুন": BN_ANSWER}
    score, counts = score_bangla(cfg, Gen(replies), "sft", Backend())
    assert score.passed == 2 and score.total == 2 and score.measured
    assert counts == {"bangla_ok": 2, "tests_ok": 1, "tests_total": 1}


def test_english_answer_not_good(cfg):
    replies = {"যোগ করুন": "Here you go.\n\n```python\ndef add(a, b):\n    return a + b\n```",
               "বুঝিয়ে বলুন": BN_ANSWER}
    score, counts = score_bangla(cfg, Gen(replies), "base", Backend())
    assert score.passed == 1 and counts["bangla_ok"] == 1 and counts["tests_ok"] == 1


def test_wrong_code_not_good(cfg):
    replies = {"যোগ করুন": BN_ANSWER + "\n\n```python\ndef add(a, b):\n    return a - b\n```", "বুঝিয়ে বলুন": BN_ANSWER}
    score, _ = score_bangla(cfg, Gen(replies), "base", Backend())
    assert score.passed == 1


def test_no_set_not_measured(make_config):
    c = load_config(make_config("eval: {bangla_set: null}"))
    score, _ = score_bangla(c, Gen({}), "base", Backend())
    assert score.measured is False


def test_bangla_resumes(cfg):
    replies = {"যোগ করুন": BN_ANSWER, "বুঝিয়ে বলুন": BN_ANSWER}
    with pytest.raises(RuntimeError, match="gpu died"):
        score_bangla(cfg, Gen(replies, raise_on_call=2), "dpo", Backend())
    gen = Gen(replies)
    score_bangla(cfg, gen, "dpo", Backend())
    assert gen.calls == 1


def test_edited_question_is_asked_again(cfg):
    replies = {"যোগ করুন": BN_ANSWER, "বুঝিয়ে বলুন": BN_ANSWER, "দুটো সংখ্যা যোগ করুন": BN_ANSWER}
    score_bangla(cfg, Gen(replies), "dpo", Backend())
    edited = [dict(SET[0], question="দুটো সংখ্যা যোগ করুন"), SET[1]]
    cfg.eval.bangla_set.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in edited), encoding="utf-8")
    gen = Gen(replies)
    score_bangla(cfg, gen, "dpo", Backend())
    assert gen.seen == ["দুটো সংখ্যা যোগ করুন"]  # বদলানো প্রশ্নটাই শুধু আবার
