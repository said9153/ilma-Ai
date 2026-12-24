"""MultiPL-E / HumanEval+ ধাঁচের ছোট প্রশ্ন: prompt (function-এর মাথা পর্যন্ত), test, stop token,
আর চ্যাট মডেলের মতো একটা ঠিক উত্তর আর একটা ভুল উত্তর। আসল dataset-এর গঠন মনে রেখে লেখা।

Perl-এ আসল MultiPL-E test `Test::Deep` ব্যবহার করে, যা সাধারণ perl image-এ নেই; এখানে সাধারণ `exit 1`।
"""


def _chat(lang: str, body: str) -> str:
    return f"Sure! Here is the function:\n\n```{lang}\n{body}\n```\n\nIt returns the sum."


# ভাষা → (prompt, tests, stop_tokens, ঠিক উত্তর, ভুল উত্তর)
CASES: dict[str, tuple[str, str, list[str], str, str]] = {
    "javascript": (
        "//Return the sum of a and b.\nfunction add(a, b){\n",
        "\nconst assert = require('node:assert');\n\n\nfunction test() {\n  let candidate = add;\n"
        "  assert.deepEqual(candidate(1, 2),3);\n  assert.deepEqual(candidate(5, 7),12);\n}\n\ntest();",
        ["\nfunction ", "\n/*", "\n//", "\nconsole.log"],
        _chat("javascript", "function add(a, b) {\n  // add them\n  if (a === undefined) { return 0; }\n  return a + b;\n}\n\n"
              "console.log(add(1, 2));"),
        _chat("javascript", "function add(a, b) {\n  return 3;\n}"),
    ),
    "typescript": (
        "//Return the sum of a and b.\nfunction add(a: number, b: number): number {\n",
        "\ndeclare var require: any;\nconst assert = require('node:assert');\n\n\nfunction test() {\n"
        "  let candidate = add;\n  assert.deepEqual(candidate(1, 2),3);\n  assert.deepEqual(candidate(5, 7),12);\n}\n\ntest();",
        ["\nfunction ", "\n/*", "\n//", "\nconsole.log"],
        _chat("typescript", "function add(a: number, b: number): number {\n    return a + b;\n}"),
        _chat("typescript", "function add(a: number, b: number): number {\n    return a * b;\n}"),
    ),
    "java": (
        "import java.util.*;\nimport java.lang.reflect.*;\n\nclass Problem {\n    // Return the sum of a and b.\n"
        "    public static long add(long a, long b) {\n",
        "    }\n    public static void main(String[] args) {\n    assert(add((1l), (2l)) == (3l));\n"
        "    assert(add((5l), (7l)) == (12l));\n    }\n\n}\n",
        ["\n    }\n"],
        # ২ ঘর indent, নিজের class আর main: dataset-এর stop token ("\n    }\n") এখানে মেলে না
        _chat("java", "import java.util.*;\n\npublic class Solution {\n  public static long add(long a, long b) {\n"
              "    if (a == 0) {\n      return b;\n    }\n    return a + b;\n  }\n\n"
              "  public static void main(String[] args) {\n    System.out.println(add(1, 2));\n  }\n}"),
        _chat("java", "class Problem {\n    public static long add(long a, long b) {\n        return a - b;\n    }\n}"),
    ),
    "c++": (
        "#include<assert.h>\n#include<bits/stdc++.h>\n// Return the sum of a and b.\nlong add(long a, long b) {\n",
        "}\nint main() {\n    auto candidate = add;\n    assert(candidate((1), (2)) == (3));\n"
        "    assert(candidate((5), (7)) == (12));\n}\n",
        ["\n}"],
        _chat("cpp", "#include <bits/stdc++.h>\nusing namespace std;\n\nlong add(long a, long b)\n{\n    return a + b;\n}\n\n"
              "int main() {\n    cout << add(1, 2) << endl;\n    return 0;\n}"),
        _chat("cpp", "long add(long a, long b) {\n    return 0;\n}"),
    ),
    "go": (
        "package add_test\n\nimport (\n    \"testing\"\n    \"fmt\"\n)\n\n// Return the sum of a and b.\n"
        "func add(a int, b int) int {\n",
        "}\n\nfunc TestAdd(t *testing.T) {\n  candidate := add\n\ttype test struct {\n\t\tactual   interface{}\n"
        "\t\texpected interface{}\n\t}\n   tests := []test{\n     { actual: candidate(1, 2), expected: 3 },\n"
        "     { actual: candidate(5, 7), expected: 12 },\n   }\n\n\tfor i, tc := range tests {\n"
        "\t\tt.Run(fmt.Sprintf(\"test num % d\", i), func(t *testing.T) {\n\t\t\tif fmt.Sprintf(\"%v\", tc.actual) != "
        "fmt.Sprintf(\"%v\", tc.expected) {\n\t\t\t\tt.Errorf(\"expected '%s', got '%s'\", tc.expected, tc.actual)\n"
        "\t\t\t}\n\t\t})\n\t}\n}\n",
        ["\nfunc", "struct", "\n// "],
        _chat("go", "package main\n\nimport \"fmt\"\n\nfunc add(a int, b int) int {\n\tsum := a + b\n\treturn sum\n}\n\n"
              "func main() {\n\tfmt.Println(add(1, 2))\n}"),
        _chat("go", "func add(a int, b int) int {\n\treturn a\n}"),
    ),
    "rust": (
        "/// Return the sum of a and b.\nfn add(a: isize, b: isize) -> isize {\n",
        "}\n\nfn main() {\n    let candidate = add;\n    assert_eq!(candidate(1, 2), 3);\n"
        "    assert_eq!(candidate(5, 7), 12);\n}\n",
        ["\n}"],
        _chat("rust", "fn add(a: isize, b: isize) -> isize {\n    let s = format!(\"{}\", a + b);\n    s.parse().unwrap()\n}\n\n"
              "fn main() {\n    println!(\"{}\", add(1, 2));\n}"),
        _chat("rust", "fn add(a: isize, b: isize) -> isize {\n    a * b\n}"),
    ),
    "php": (
        "<?php\n// Return the sum of a and b.\nfunction add($a, $b) {\n",
        "}\n\nfunction candidate(...$args) {\n    return add(...$args);\n}\n\nfunction test(): void {\n"
        "    if (candidate(1, 2) !== 3) { throw new Exception(\"Test failed!\"); }\n"
        "    if (candidate(5, 7) !== 12) { throw new Exception(\"Test failed!\"); }\n}\n\ntest();",
        ["\nfunction", "\n?>", "\n//", "\n#"],
        _chat("php", "<?php\nfunction add($a, $b) {\n    return $a + $b;\n}\n\necho add(1, 2);\n?>"),
        _chat("php", "<?php\nfunction add($a, $b) {\n    return \"3\";\n}"),
    ),
    "ruby": (
        "# Return the sum of a and b.\ndef add(a, b)\n",
        "require 'test/unit'\nclass TestHumanEval < Test::Unit::TestCase\n  def test_add\n    candidate = method(:add)\n"
        "    assert_equal(3, candidate.call(1, 2))\n    assert_equal(12, candidate.call(5, 7))\n  end\nend\n",
        ["\nclass", "\ndef", "\n#", "\n\n"],
        _chat("ruby", "def add(a, b)\n  a + b\nend\n\nputs add(1, 2)"),
        _chat("ruby", "def add(a, b)\n  3\nend"),
    ),
    "perl": (
        "# Return the sum of a and b.\nsub add {\n    my($a, $b) = @_;\n",
        "}\n\nsub testhumaneval {\n    my $candidate = \\&add;\n    if($candidate->(1, 2) == 3) {\n        print \"ok!\" }"
        "else{\n        exit 1;\n        }\n    if($candidate->(5, 7) == 12) {\n        print \"ok!\" }else{\n"
        "        exit 1;\n        }\n}\n\ntesthumaneval();",
        ["\nsub", "\n#", "\n\n"],
        _chat("perl", "sub add {\n    my ($a, $b) = @_;\n    return $a + $b;\n}\n\nprint add(1, 2), \"\\n\";"),
        _chat("perl", "sub add {\n    my ($a, $b) = @_;\n    return 3;\n}"),
    ),
    "shell": (
        "#!/bin/bash\n# Return the sum of a and b.\n#\n# $1 is an integer\n# $2 is an integer\nadd() {\n",
        "}\n\ncandidate() {\n    add \"$@\"\n}\n\nset -e\nrun_test() {\n    [[ $(candidate \"1\" \"2\") = \"3\" ]]\n"
        "    [[ $(candidate \"5\" \"7\") = \"12\" ]]\n}\n\nrun_test",
        ["\n}"],
        _chat("bash", "#!/bin/bash\nadd() {\n  local a=$1\n  local b=$2\n  echo $(( a + b ))\n}\n\nadd \"$@\""),
        _chat("bash", "add() {\n  echo 3\n}"),
    ),
}

# HumanEval+ ধাঁচ: test-এ `def check(candidate)`, program-এর শেষে check(entry_point)
PY_PROMPT = 'from typing import List\n\n\ndef add(a: int, b: int) -> int:\n    """Return the sum of a and b.\n    >>> add(1, 2)\n    3\n    """\n'
PY_TESTS = "\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n    assert candidate(5, 7) == 12\n"
PY_FULL = _chat("python", "def add(a: int, b: int) -> int:\n    return a + b\n\n\nif __name__ == '__main__':\n    print(add(1, 2))")
PY_BODY = _chat("python", "    return a + b")
PY_WRONG = _chat("python", "def add(a: int, b: int) -> int:\n    return 3")
