"""Programming language-এর নাম এক রকম করা: "py", "Python", "python3" → "python"।"""

from __future__ import annotations

# canonical নাম → তার অন্য নামগুলো (সব ছোট হাতে)
_GROUPS: dict[str, tuple[str, ...]] = {
    "python": ("py", "python3", "py3"), "javascript": ("js", "node", "nodejs", "jsx", "mjs"),
    "typescript": ("ts", "tsx"), "java": (), "c": ("h",), "c++": ("cpp", "cc", "cxx", "hpp"),
    "c#": ("csharp", "cs"), "go": ("golang",), "rust": ("rs",), "php": (), "ruby": ("rb",),
    "kotlin": ("kt", "kts"), "swift": (), "scala": ("sc",), "shell": ("bash", "sh", "zsh", "console"),
    "lua": (), "r": (), "perl": ("pl",), "julia": ("jl",), "dart": (), "sql": ("mysql", "postgresql", "sqlite", "plsql", "tsql"),
    "html": ("htm", "xhtml"), "css": ("scss", "sass", "less"), "haskell": ("hs",), "elixir": ("ex", "exs"),
    "erlang": ("erl",), "clojure": ("clj", "cljs"), "f#": ("fsharp", "fs"), "ocaml": ("ml",),
    "fortran": ("f90", "f95", "f"), "cobol": ("cbl",), "matlab": ("octave",), "objective-c": ("objc", "objective-c++", "objc++"),
    "powershell": ("ps1", "pwsh"), "groovy": ("gradle",), "visual basic": ("vb", "vbnet", "vb.net", "vba"),
    "zig": (), "nim": (), "crystal": ("cr",), "d": (), "assembly": ("asm", "nasm", "x86asm", "gas"),
    "verilog": ("v", "systemverilog", "sv"), "vhdl": (), "solidity": ("sol",), "yaml": ("yml",),
    "json": ("jsonc", "json5"), "dockerfile": ("docker",), "makefile": ("make", "mk"), "cmake": (),
    "common lisp": ("lisp", "commonlisp", "cl"), "scheme": (), "racket": ("rkt",), "prolog": (),
    "tcl": (), "awk": ("gawk",), "coffeescript": ("coffee",), "elm": (), "purescript": ("purs",),
    "idris": (), "agda": (), "ada": ("adb", "ads"), "pascal": ("delphi", "pas", "objectpascal"),
    "vue": (), "svelte": (), "graphql": ("gql",), "protobuf": ("proto",), "latex": ("tex",),
    "markdown": ("md",), "toml": (), "xml": ("xsd", "xsl"), "batchfile": ("bat", "cmd", "batch"),
    "apl": (), "smalltalk": ("st",), "vim script": ("vim", "viml"), "emacs lisp": ("elisp", "el"),
    "hack": (), "haxe": ("hx",), "standard ml": ("sml",), "lean": (), "coq": (), "cuda": ("cu",),
    "glsl": ("hlsl",), "mathematica": ("wolfram", "wl"), "sas": (), "stata": (), "abap": (),
    "apex": (), "cython": ("pyx",), "terraform": ("hcl", "tf"), "nix": (), "jsonnet": (),
    "thrift": (), "restructuredtext": ("rst",), "pony": (), "red": (), "rebol": (),
    "vala": (), "mojo": (), "gleam": (), "elixir eex": ("eex", "heex"), "jinja": ("j2", "jinja2"),
    "stylus": ("styl",), "postscript": ("ps",), "forth": (), "q": ("kdb",), "sed": (),
}

# কোড না, এমন tag: এগুলো দিয়ে ভাষা ঠিক হয় না
NON_CODE = frozenset({"text", "txt", "plaintext", "plain", "output", "none", "nohighlight", "log"})

ALIASES: dict[str, str] = {}
for _name, _aliases in _GROUPS.items():
    ALIASES[_name] = _name
    for _a in _aliases:
        ALIASES.setdefault(_a, _name)


def canonical(name: str | None) -> str | None:
    """জানা নাম হলে canonical নাম; অজানা হলে ছোট হাতের নামটাই (কোনো ভাষা হারায় না); খালি হলে None।"""
    if not name or not name.strip():
        return None
    key = name.strip().lower()
    if key in NON_CODE:
        return None
    return ALIASES.get(key, key)
