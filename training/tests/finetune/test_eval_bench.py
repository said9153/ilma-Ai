import json

from finetune.config import load_config
from finetune.eval.bench import BenchProblem, load_benchmarks

EVAL = """
eval_sets:
  - {name: hep, hf_id: evalplus/humanevalplus, split: test, license: mit, format: instruction,
     fields: {instruction: prompt, response: canonical_solution}}
  - {name: mpe, hf_id: nuprl/MultiPL-E, split: test, license: x, format: text, fields: {text: prompt}}
eval:
  max_problems: %s
  benchmarks:
    - {name: hep, hf_id: evalplus/humanevalplus, split: test, license: mit, format: benchmark,
       fields: {prompt: prompt, tests: test, entry_point: entry_point, reference: canonical_solution}}
    - {name: mpe, hf_id: nuprl/MultiPL-E, subsets: [humaneval-cpp, humaneval-rs], split: test, license: x,
       format: benchmark, fields: {prompt: prompt, tests: tests, stop_tokens: stop_tokens}}
"""

HE = [{"prompt": f"def f{i}():\n    \"\"\"doc\"\"\"\n", "test": f"def check(candidate):\n    assert candidate() == {i}\n",
       "entry_point": f"f{i}", "canonical_solution": f"    return {i}\n"} for i in range(5)]


def loader(spec, subset, split):
    if spec.name == "hep":
        return HE
    if subset == "humaneval-cpp":
        return [{"prompt": "int f() {", "tests": "}\nint main() {}", "stop_tokens": ["\n}"]}]
    return [{"prompt": "fn f() -> i32 {", "tests": "}\nfn main() {}", "stop_tokens": json.dumps(["\n}", "\nfn "])},
            {"prompt": "", "tests": "x"}]


def cfg(make_config, max_problems="null"):
    return load_config(make_config(EVAL % max_problems))


def test_load_python_benchmark(make_config):
    probs = [p for p in load_benchmarks(cfg(make_config), loader) if p.bench == "hep"]
    assert len(probs) == 5
    p = probs[0]
    assert isinstance(p, BenchProblem)
    assert p.language == "python" and p.entry_point == "f0" and p.reference == "    return 0\n"
    assert p.stop_tokens == [] and p.tests.startswith("def check")
    assert p.id == "hep:0"


def test_load_multipl_e_language_from_subset(make_config):
    probs = {p.bench: p for p in load_benchmarks(cfg(make_config), loader) if p.bench.startswith("mpe")}
    assert set(probs) == {"mpe:humaneval-cpp", "mpe:humaneval-rs"}
    assert probs["mpe:humaneval-cpp"].language == "c++" and probs["mpe:humaneval-rs"].language == "rust"
    assert probs["mpe:humaneval-cpp"].stop_tokens == ["\n}"]
    assert probs["mpe:humaneval-rs"].stop_tokens == ["\n}", "\nfn "]
    assert probs["mpe:humaneval-cpp"].reference is None and probs["mpe:humaneval-cpp"].entry_point is None


def test_rows_without_prompt_skipped(make_config):
    rs = [p for p in load_benchmarks(cfg(make_config), loader) if p.bench == "mpe:humaneval-rs"]
    assert len(rs) == 1


def test_max_problems_per_row(make_config):
    probs = [p for p in load_benchmarks(cfg(make_config, 2), loader) if p.bench == "hep"]
    assert [p.id for p in probs] == ["hep:0", "hep:1"]


def test_language_field_overrides_subset(make_config):
    def lang_loader(spec, subset, split):
        return [{"prompt": "p", "test": "t", "lang": "js"}]
    text = EVAL.replace("fields: {prompt: prompt, tests: test, entry_point: entry_point, reference: canonical_solution}",
                        "fields: {prompt: prompt, tests: test, language: lang}")
    c = load_config(make_config(text % "null"))
    probs = [p for p in load_benchmarks(c, lang_loader) if p.bench == "hep"]
    assert probs[0].language == "javascript"
