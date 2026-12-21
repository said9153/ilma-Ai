"""প্রতিটা ভাষায় একটা ছোট add(a, b) সমাধান আর তার test। ভুল উত্তরে test non-zero exit দেয়।

test-এর নিয়ম harness.py অনুযায়ী: Java-তে `Solution.add` ডাকে `Main` class থেকে, C#-এ `IlmaTests.Main` থেকে,
Go-তে `func TestIlma`, Rust-এ `#[test]` function, C/C++-এ test-এর নিজের `main`।
"""

_PASSING: dict[str, tuple[str, str]] = {
    "python": ("def add(a, b):\n    return a + b", "assert add(1, 2) == 3"),
    "javascript": ("function add(a, b) { return a + b; }", "if (add(1, 2) !== 3) { process.exit(1); }"),
    "typescript": ("function add(a: number, b: number): number { return a + b; }",
                   'if (add(1, 2) !== 3) { throw new Error("wrong"); }'),
    "java": ("class Solution {\n    static int add(int a, int b) { return a + b; }\n}",
             "public class Main {\n    public static void main(String[] args) {\n"
             "        if (Solution.add(1, 2) != 3) System.exit(1);\n    }\n}"),
    "c": ("int add(int a, int b) { return a + b; }", "int main(void) { return add(1, 2) == 3 ? 0 : 1; }"),
    "c++": ("int add(int a, int b) { return a + b; }", "int main() { return add(1, 2) == 3 ? 0 : 1; }"),
    "c#": ("class Solution {\n    public static int Add(int a, int b) { return a + b; }\n}",
           "class IlmaTests {\n    static void Main() {\n"
           "        if (Solution.Add(1, 2) != 3) System.Environment.Exit(1);\n    }\n}"),
    "go": ("package main\n\nfunc add(a, b int) int { return a + b }",
           'package main\n\nimport "testing"\n\nfunc TestIlma(t *testing.T) {\n\tif add(1, 2) != 3 {\n\t\tt.Fatal("wrong")\n\t}\n}'),
    "rust": ("fn add(a: i32, b: i32) -> i32 { a + b }", "    #[test]\n    fn ilma() { assert_eq!(add(1, 2), 3); }"),
    "php": ("<?php\nfunction add($a, $b) { return $a + $b; }", "if (add(1, 2) !== 3) { exit(1); }"),
    "ruby": ("def add(a, b)\n  a + b\nend", "exit 1 unless add(1, 2) == 3"),
    "shell": ("add() { echo $(( $1 + $2 )); }", '[ "$(add 1 2)" = "3" ] || exit 1'),
    "perl": ("sub add { my ($x, $y) = @_; return $x + $y; }", "exit 1 unless add(1, 2) == 3;"),
    "r": ("add <- function(a, b) a + b", "if (add(1, 2) != 3) quit(status = 1)"),
    "julia": ("add(a, b) = a + b", "using Test\n@test add(1, 2) == 3"),
    "swift": ("func add(_ a: Int, _ b: Int) -> Int { return a + b }", "precondition(add(1, 2) == 3)"),
    "dart": ("int add(int a, int b) => a + b;",
             "void main() {\n  if (add(1, 2) != 3) throw Exception('wrong');\n}"),
}

# (সমাধান, ঠিক test, ভুল test) — ভুল test-এ প্রত্যাশিত উত্তর 3-এর জায়গায় 4
CASES: dict[str, tuple[str, str, str]] = {
    lang: (code, tests, tests.replace("3", "4")) for lang, (code, tests) in _PASSING.items()
}


def _chat(lang: str, body: str) -> str:
    return f"Here is a clean solution:\n\n```{lang}\n{body}\n```\n\nIt adds the two numbers and runs in O(1)."


# চ্যাট মডেল যেভাবে উত্তর লেখে: পুরো class, নিজের main, উদাহরণ, input পড়া। CASES[lang][1]-এ এগুলো pass করা উচিত।
CHAT_CASES: dict[str, str] = {
    "python": _chat("python", 'def add(a, b):\n    """Return the sum."""\n    return a + b\n\n\n'
                    'if __name__ == "__main__":\n    x, y = map(int, input().split())\n    print(add(x, y))'),
    "java": _chat("java", "package com.example;\n\nimport java.util.*;\n\nclass Pair {\n    int a, b;\n}\n\n"
                  "public class Solution {\n    public static int add(int a, int b) {\n        return a + b;\n    }\n\n"
                  "    public static void main(String[] args) {\n        System.out.println(add(2, 3));\n    }\n}"),
    "c": _chat("c", '#include <stdio.h>\n\nint add(int a, int b) {\n    return a + b;\n}\n\n'
               'int main(void) {\n    printf("%d\\n", add(2, 3));\n    return 0;\n}'),
    "c++": _chat("cpp", "#include <bits/stdc++.h>\nusing namespace std;\n\nint add(int a, int b) { return a + b; }\n\n"
                 "int main() {\n    cout << add(2, 3) << endl;\n    return 0;\n}"),
    "go": _chat("go", 'package main\n\nimport "fmt"\n\nfunc add(a, b int) int {\n\treturn a + b\n}\n\n'
                'func main() {\n\tfmt.Println(add(2, 3))\n}'),
    "rust": _chat("rust", 'fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n\nfn main() {\n    println!("{}", add(2, 3));\n}'),
    "dart": _chat("dart", "int add(int a, int b) {\n  return a + b;\n}\n\nvoid main() {\n  print(add(2, 3));\n}"),
    "c#": _chat("csharp", "using System;\n\npublic class Solution\n{\n    public static int Add(int a, int b) => a + b;\n\n"
                "    public static void Main(string[] args)\n    {\n        Console.WriteLine(Add(2, 3));\n    }\n}"),
}
