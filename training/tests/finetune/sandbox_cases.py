"""প্রতিটা ভাষায় একটা ছোট add(a, b) সমাধান আর তার test। ভুল উত্তরে test non-zero exit দেয়।

MultiPL-E-এর ধাঁচ: সমাধানের পরে test জোড়া হয় (Java/C#-এ class খোলা থাকে, test-এ main আর বন্ধনী)।
"""

_PASSING: dict[str, tuple[str, str]] = {
    "python": ("def add(a, b):\n    return a + b", "assert add(1, 2) == 3"),
    "javascript": ("function add(a, b) { return a + b; }", "if (add(1, 2) !== 3) { process.exit(1); }"),
    "typescript": ("function add(a: number, b: number): number { return a + b; }",
                   'if (add(1, 2) !== 3) { throw new Error("wrong"); }'),
    "java": ("class Problem {\n    static int add(int a, int b) { return a + b; }",
             "    public static void main(String[] args) {\n        if (add(1, 2) != 3) System.exit(1);\n    }\n}"),
    "c": ("int add(int a, int b) { return a + b; }", "int main(void) { return add(1, 2) == 3 ? 0 : 1; }"),
    "c++": ("int add(int a, int b) { return a + b; }", "int main() { return add(1, 2) == 3 ? 0 : 1; }"),
    "c#": ("class Problem {\n    public static int Add(int a, int b) { return a + b; }",
           "    static void Main() {\n        if (Add(1, 2) != 3) System.Environment.Exit(1);\n    }\n}"),
    "go": ("package main\n\nfunc add(a, b int) int { return a + b }",
           'func main() {\n\tif add(1, 2) != 3 {\n\t\tpanic("wrong")\n\t}\n}'),
    "rust": ("fn add(a: i32, b: i32) -> i32 { a + b }", "fn main() { assert_eq!(add(1, 2), 3); }"),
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
