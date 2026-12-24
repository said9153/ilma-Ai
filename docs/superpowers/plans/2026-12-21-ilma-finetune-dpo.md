# Ilma Fine-tune: Problems, Sample and DPO — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build test-backed coding problems in up to 17 languages, have the SFT model write several answers to each, and train on pass-vs-fail pairs with DPO. Running the answers is done by plan 3's `execute` stage.

**Architecture:**

- **Test harness** (`sandbox/harness.py`). Each language gets its own test harness, which fixes the sandbox review's finding I4. The model's answer and the tests become separate files, or the model's `main` is renamed. So a correct chat-style answer is graded on correctness, not on layout:
  - a closed `public class`
  - its own `main`
  - a helper class placed first
  - `package main`
- **`problems` stage:**
  1. Loads Python problem sets that come with tests and checks their licenses.
  2. Drops eval-set contamination, then checks each problem by running it.
  3. Has a large model translate each problem into the other runner languages, keeping a translation only if its reference solution **passes** and a deliberately wrong solution **fails**.
- **`sample` stage:** writes `n` answers per problem with the SFT adapter (vLLM on GPU; `transformers` for CPU tests).
- **`dpo` stage:**
  1. Pairs passing answers with failing ones from the same problem.
  2. Keeps training the SFT adapter with TRL's DPO, and TRL keeps a frozen copy of that adapter as the reference.
  3. The result is one adapter on top of base: `dpo/adapter`, which export will use.

**Tech Stack:** Python 3.10+, TRL 1.20 `DPOTrainer`, PEFT, transformers 5, vLLM (GPU only, with LoRA), plan 3's sandbox, pytest.

Verified on this machine:

- `go test -vet=off .` passes for `package main` with or without the model's own `func main`.
- `#define main ilma_user_main … #undef main` lets a C file hold the model's `main` and the test's `main`.
- `javac -d out *.java && java -cp out Main` works when `Solution.java` has had `package` and `public` stripped, and has its own `main` and a helper class.
- `rustc --edition 2021 --test` with the model's `fn main` passes.
- TRL 1.20 has no `model_adapter_name`/`ref_adapter_name`. A `PeftModel` with a loaded adapter passed as `model` with `ref_model=None` gets a frozen `"ref"` copy of that adapter (`trl/trainer/dpo_trainer.py`, branch `is_peft_model(model) and ref_model is None`).

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md`, sections 5.1 (stage table), 5.4 (problems, samples, pairs, DPO) and 5.8. Previous plans: `…-data-pipeline.md`, `…-sft.md`, `…-sandbox.md`.

**Decisions this plan makes where the spec is silent or would not work as written:**

1. **`problems` is its own stage, between `sft` and `sample`.** The spec's table has `data` write `problems.jsonl`, but checking and translating problems needs Docker and a GPU, while `data` is CPU-only and network-light. STAGES becomes `("data", "bangla", "sft", "problems", "sample", "execute", "dpo", "eval", "export")`.
2. **Problems in languages other than Python come from verified translation.** MultiPL-E is an eval set and cannot be trained on, and the other test-backed training sets are Python. So the spec's "as many languages as possible" goal is met by translating, which the spec allows: §৭ leaves the datasets to the builder. A translation is kept only when its reference passes and its wrong solution fails in the sandbox.
3. **Which answers can be "rejected" in a pair:** `fail`, `timeout` and `no_code`. Never `error` or `unsupported`, because those say nothing about the answer.
4. **The sample prompt tells the model:** use exactly this signature, put the solution in one code block, no `main` or example usage, and no input reading. The harness still copes with answers that ignore this.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run from `training/`. CLI: `python -m finetune <stage> --config <yaml>`.
- After this plan, only `eval` and `export` still exit 2 with `stage '<name>' is not implemented yet`.
- Heavy imports (`torch`, `transformers`, `trl`, `peft`, `vllm`, `datasets`) only inside functions. The light test venv (no torch) must still pass, and those tests skip with `pytest.importorskip`.
- No network in tests: Hugging Face access is injected (`loader`, `fetch_license`). Model calls are injected (`Generate`-style callables), and code is run through an injected `Backend`.
- Every setting lives in YAML (`problems:`, `sample:`, `dpo:`). Spark defaults are in `configs/spark.yaml`, with `# verify on huggingface.co` above each dataset.
- Spec 5.4: pairs come from one problem only; a problem whose answers are all pass or all fail gives no pair.
- Spec 3: licenses are checked before anything is loaded, and only the allowed license list is accepted (reuse `check_licenses`).
- Spec 2: eval questions never reach training (reuse `ContaminationIndex` with `cfg.clean.contamination_ngram` over the eval sets).
- Language names are canonical (`finetune.data.languages.canonical`): `c++`, `c#`, `shell`.
- Every long GPU step appends its results in chunks and can be resumed; a re-run skips ids already written.
- A Hugging Face token comes only from the environment. Bangla prose in comments and docs; English identifiers.

## Review Focus

1. **A correct chat-style answer** gets `pass`. Examples: Java `public class Solution` with `package` and `main`; C++ with `main` and `#include <bits/stdc++.h>`; Go with `package main` and a demo `main`; Dart with `main`; Python with `if __name__ == "__main__": print(solve(input()))`. → Task 1, `sandbox_cases.CHAT_CASES`.
2. **A translation whose tests can never fail, or whose reference does not pass** → dropped, counted per reason. An `error` or `timeout` while checking also drops it; it is never kept. → Task 3.
3. **A crash in the middle of `problems`, `sample` or `dpo`** → a re-run continues without duplicate ids and without generating finished work again. → Tasks 3, 4, 6.
4. **Identical chosen and rejected text, `error` rows, or all-pass/all-fail problems** → never become pairs. Rejected answers are only `fail`, `timeout` or `no_code`. → Task 5.
5. **A problem whose prompt appears in HumanEval/MBPP** → removed before translation, so it cannot leak into 17 languages. → Task 2.

---

## File Structure

| File | Responsibility |
|---|---|
| `finetune/sandbox/harness.py` | `assemble(language, code, tests) -> dict[str, str]`: the files to run, per language |
| `finetune/sandbox/runners.py` | commands changed to run the harness files; `Runner.filename` removed |
| `finetune/sandbox/backend.py` | `Backend.run(runner, files: dict[str, str])` |
| `finetune/sandbox/program.py` | keeps `extract_code`; `build_program` removed |
| `finetune/execute/stage.py` | uses `assemble` |
| `finetune/config.py` | + `ProblemsConfig`, `SampleConfig`, `DpoConfig`; `DatasetSpec.format` gains `"problem"` |
| `finetune/problems/schema.py` | `Problem`, `read_problems`, `append_problems` |
| `finetune/problems/load.py` | Python problem sets → contamination-checked, executed `Problem`s |
| `finetune/problems/translate.py` | prompt, reply parsing, checked translation |
| `finetune/problems/stage.py` | `run_problems`, report |
| `finetune/generate.py` | `ChatGenerate`; `vllm_chat`, `hf_chat` engines |
| `finetune/sample/prompt.py` | `build_messages(problem, system_prompt)` |
| `finetune/sample/stage.py` | `run_sample` |
| `finetune/dpo/pairs.py` | `build_pairs` |
| `finetune/dpo/train.py` | `run_dpo` |
| `finetune/__main__.py` | wires `problems`, `sample`, `dpo` |
| `finetune/configs/{tiny,spark}.yaml`, `finetune/README.md`, `.github/workflows/finetune-tests.yml` | settings, docs, CI |

---

### Task 1: Per-language test harness (review finding I4)

**Files:**
- Create: `training/finetune/sandbox/harness.py`
- Modify: `training/finetune/sandbox/runners.py`, `training/finetune/sandbox/backend.py`, `training/finetune/sandbox/program.py`, `training/finetune/execute/stage.py`, `training/tests/finetune/sandbox_cases.py`
- Test: `training/tests/finetune/test_harness.py`, plus updates to `test_backend.py`, `test_program.py`, `test_runners.py` and `test_execute.py` for the new interface

**Interfaces:**
- Produces:
  - `assemble(language: str, code: str, tests: str) -> dict[str, str]`: file name → content. Raises `KeyError` for a language with no runner. Layout per canonical language:

    | language | files | rule |
    |---|---|---|
    | python | `solution.py` = code; `main.py` = `from solution import *\n\n` + tests | a `__main__` guard in the answer does not run |
    | javascript, typescript, ruby, perl, r, julia, swift, shell | one file (`main.js`, `main.ts`, `main.rb`, `main.pl`, `main.r`, `main.jl`, `main.swift`, `main.sh`) = code + `\n\n` + tests | top-level demo code just runs |
    | php | `main.php` = code with a trailing `?>` removed, `<?php` added if missing, + tests | |
    | java | `Solution.java` = code with `package …;` lines removed and `public ` removed before top-level `class/interface/enum/record` (`^public\s+((?:final\|abstract\|sealed)\s+)?(class\|interface\|enum\|record)\b` → `\1\2`); `Main.java` = tests (a `public class Main` with `main`) | |
    | c, c++ | `main.c`/`main.cpp` = `#define main ilma_user_main\n` + code + `\n#undef main\n` + tests | the test's `main` is the real one |
    | c# | `Solution.cs` = code; `IlmaTests.cs` = tests (a `class IlmaTests` with `static void Main`) | |
    | go | `main.go` = code, with `package main\n\n` added if no `package` line; `main_test.go` = tests (`package main` + `func TestIlma(t *testing.T)`) | |
    | rust | `main.rs` = code + `\n\n#[cfg(test)]\nmod ilma_tests {\n    use super::*;\n` + tests + `\n}\n` | tests are `#[test]` fns |
    | dart | `solution.dart` = code; `main.dart` = `import 'solution.dart' hide main;\n\n` + tests | |

  - `RUNNERS[...].command` changes:
    - java `javac -d out *.java && java -cp out Main`
    - c# `dotnet new console -o p --force >/dev/null && rm -f p/Program.cs && cp *.cs p/ && dotnet run --project p -p:StartupObject=IlmaTests`
    - go `go mod init ilma >/dev/null 2>&1; go test -vet=off .`
    - rust `rustc --edition 2021 --test -O -o t main.rs && ./t`
    - dart `dart run main.dart`
    - python `python3 main.py`
    - the rest are unchanged
  - `Runner.filename` is removed.
  - `Backend.run(runner: Runner, files: dict[str, str]) -> RunResult`, in Docker and Local. Every file is written into the source dir (mode 0644); names with `/` or `..` raise `ValueError`.
  - `program.build_program` is removed and `extract_code` is unchanged. `execute` runs `backend.run(runner, assemble(language, code, tests))`.
  - `tests/finetune/sandbox_cases.py`:
    - `CASES: dict[str, tuple[str, str, str]]` is rewritten for the new conventions: Java calls `Solution.add`, C# calls `Solution.Add` from `IlmaTests.Main`, Go uses `func TestIlma`, and Rust uses `#[test] fn ilma()`.
    - New `CHAT_CASES: dict[str, str]`: realistic chat answers that pass `CASES[lang][1]` for python, java, c, c++, go, rust, dart, c#. Each is wrapped in a fenced block with a sentence before and after, as a chat model writes, and carries the Review Focus 1 patterns.

- [ ] **Step 1: Write the failing tests** in `test_harness.py`:
  - `test_python_main_guard_not_run`: `assemble("python", 'def add(a,b): return a+b\nif __name__ == "__main__":\n    print(add(int(input()), 1))', "assert add(1,2)==3")`. `main.py` starts with `from solution import *`.
  - `test_java_strips_public_and_package`: `Solution.java` has no `package` and no `public class`, and a `public static` method stays `public static`.
  - `test_c_renames_user_main`: the content starts with `#define main ilma_user_main` and has `#undef main` before the tests.
  - `test_go_adds_package_when_missing`: a body without a `package` line gets `package main`.
  - `test_unknown_language_raises`: `assemble("kotlin", …)` raises `KeyError`.
  - `test_backend_rejects_path_names`: `LocalBackend.run(runner, {"../x": ""})` raises `ValueError`.
  - Parametrized over `CHAT_CASES` with the local backend (skip when the toolchain is missing): `test_chat_answer_passes[<lang>]` checks that `extract_code` then `assemble` then run gives `pass`.
  - Update `test_backend.py`'s local and Docker pass/fail tests to run `assemble(lang, code, tests)`.
- [ ] **Step 2: Run** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest tests/finetune -q`. Expected: the new tests FAIL (no `harness` module).
- [ ] **Step 3: Implement** `harness.py`, the runner commands, `Backend.run(runner, files)`, and the `execute` change; delete `build_program` and its test.
- [ ] **Step 4: Run** the same command. Expected:
  - every test passes
  - local pass/fail is green for python, javascript, typescript, java, c, c++, go, rust, php, ruby, shell, perl
  - `test_chat_answer_passes` is green for python, java, c, c++, go, rust, and skipped for dart and c# (no toolchain here)
- [ ] **Step 5: Commit** `git commit -m "Run answers and tests as separate files per language, so chat-style answers are graded fairly"`

### Task 2: Problem schema and Python problem loading

**Files:**
- Modify: `training/finetune/config.py`, `training/finetune/configs/tiny.yaml`
- Create: `training/finetune/problems/__init__.py`, `training/finetune/problems/schema.py`, `training/finetune/problems/load.py`
- Test: `training/tests/finetune/test_problems_load.py`, `training/tests/finetune/test_config.py`

**Interfaces:**
- Consumes: `check_licenses`, `ContaminationIndex`, `iter_examples` (eval sets), `Loader`, `Backend`, `assemble`, `runner_for`
- Produces:
  - `DatasetSpec.format` gains `"problem"`. Its `fields` map `prompt`, `tests` (a string, or a list of strings joined with `\n`), and optionally `entry_point` and `reference`.
  - `ProblemsConfig` (`cfg.problems`):

    | field | default |
    |---|---|
    | `sets: list[DatasetSpec]` | `[]` |
    | `languages: list[str]` | all 17 runner languages except python |
    | `per_language: int` | `2000` |
    | `model` | `"Qwen/Qwen2.5-Coder-32B-Instruct"` |
    | `engine: "vllm" \| "hf"` | `"vllm"` |
    | `max_tokens` | `2048` |
    | `tensor_parallel_size` | `1` |
    | `max_model_len` | `8192` |
    | `gpu_memory_utilization` | `0.9` |
    | `chunk_size` | `500` |
    | `seed` | `1234` |

    `languages` entries are canonicalised; an unknown one, or one with no runner, is a `ConfigError`. Every entry in `sets` must be `format: problem`.
  - `Problem` (frozen dataclass): `id: str`, `source: str`, `language: str`, `prompt: str`, `tests: str`, `entry_point: str | None`, `signature: str | None`, `reference: str | None`, `origin: str | None` (for a translation, the `id` it came from).
    - `to_dict()` and `Problem.from_dict(d)`.
    - `read_problems(path) -> list[Problem]` drops a partly written last line, like plan 3's `_repair_tail`.
    - `append_problems(path, problems)` writes one line each, then flushes.
    - Ids: `f"{set_name}:{index}:python"` for loaded problems; `f"{origin_base}:{language}"` for translations, where `origin_base` is the id without `:python`.
  - `LoadReport(loaded: int, malformed: int, contaminated: int, duplicates: int, failed_check: int, kept: int)`.
  - `load_python_problems(cfg, loader, fetch_license, backend) -> tuple[list[Problem], LoadReport]`:
    1. Check the licenses of `cfg.problems.sets`.
    2. Build the contamination index from `cfg.eval_sets` (`EmptyStageError` if an eval set gives no rows, the same rule as `run_data`).
    3. Drop rows with no prompt or no tests, then contaminated prompts (on `prompt + "\n" + tests`), then exact duplicate prompts (whitespace-normalised hash).
    4. Rows with a `reference` must pass `assemble("python", reference, tests)` on the backend. A row without a reference is kept untested.
- [ ] **Step 1: Write the failing tests:**
  - `test_problem_roundtrip`
  - `test_read_problems_drops_partial_last_line`
  - `test_config_problems_defaults` (`len(languages) == 16`, no `python`)
  - `test_config_rejects_unknown_language` (`kotlin` → `ConfigError`)
  - `test_problem_set_must_be_problem_format`
  - `test_load_joins_list_tests`: `tests: ["assert f(1)==1", "assert f(2)==2"]` becomes one string with two lines
  - `test_load_drops_contaminated`: a problem whose prompt is an eval-set prompt is removed
  - `test_load_drops_duplicates`
  - `test_load_drops_failing_reference`: a fake backend returns `fail` for the reference containing `BROKEN`, so `failed_check == 1`
  - `test_load_checks_license_first`: the license fetcher raises, so `LicenseError` comes before any row is loaded

  All use an in-memory `loader` and a fake backend, like `test_execute.FakeBackend`.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_problems_load.py tests/finetune/test_config.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement**, reusing `finetune.data` helpers. A `problem` row is mapped only by `load.py`; `sources.row_to_example` is unchanged.
- [ ] **Step 4: Run** the same command. Expected: PASS. Then run the whole suite.
- [ ] **Step 5: Commit** `git commit -m "Load test-backed Python problems: license, contamination and execution checks"`

### Task 3: Checked translation and the `problems` stage

**Files:**
- Create: `training/finetune/generate.py`, `training/finetune/problems/translate.py`, `training/finetune/problems/stage.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_translate.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `load_python_problems`, `Problem`, `read_problems`, `append_problems`, `assemble`, `runner_for`, `Backend`, `make_backend`, `docker_available`, `missing_images`
- Produces:
  - `generate.py`:
    - `ChatGenerate = Callable[[list[list[dict]], int], list[list[str | None]]]`: conversations and `n` in, `n` replies per conversation out, with `None` for a reply cut off by `max_tokens`.
    - `vllm_chat(model: str, *, adapter: Path | None, lora_rank: int, temperature: float, top_p: float, max_tokens: int, tensor_parallel_size: int, max_model_len: int, gpu_memory_utilization: float, seed: int) -> ChatGenerate`:
      - `LLM(enable_lora=adapter is not None, max_lora_rank=lora_rank, …)`
      - `SamplingParams(n=n, …)`, built per call
      - `LoRARequest("ilma", 1, str(adapter))` when an adapter is set
    - `hf_chat(model: str, *, adapter: Path | None, temperature: float, top_p: float, max_tokens: int, seed: int) -> ChatGenerate`: `transformers` `generate` with `num_return_sequences=n`, `do_sample=temperature > 0`, the tokenizer's chat template, and the adapter loaded with `PeftModel.from_pretrained`. It accepts `"tiny-random"` through `finetune.tiny_model.build_tiny`.
  - `translate.py`:
    - `TRANSLATE_PROMPT` asks for exactly four fenced blocks, under the headings `### signature`, `### tests`, `### solution`, `### wrong`.
      - Per-language rules come from `harness`: the Java class name `Solution` and test class `Main`; C# `IlmaTests.Main`; Go `TestIlma`; Rust `#[test]` fns; C/C++ tests with their own `main`.
      - The prompt also says: tests exit non-zero on a wrong answer, and "wrong" is a plausible bug, not a syntax error.
    - `parse_translation(reply: str) -> dict[str, str] | None`: the four sections, or `None` when any is missing or empty.
    - `check_translation(problem: Problem, language: str, parts: dict, backend) -> str | None`: returns `None` when accepted. Otherwise it returns the reason:
      - `"reference_failed"` when the reference status is not `pass`
      - `"wrong_passed"` when the wrong solution gives `pass`
      - `"wrong_not_fail"` when the wrong solution gives `error`, `timeout` or `no_code`
      - an infrastructure `error` on the reference counts as `"reference_failed"`
  - `ProblemsReport(python: LoadReport, translated: dict[str, int], rejected: dict[str, dict[str, int]], done_before: int)`.
  - `run_problems(cfg, loader, fetch_license, backend, generate: ChatGenerate) -> ProblemsReport`:
    1. Writes `work_dir/problems/problems.jsonl` (Python rows first, on the first run only), then `report.json` and `report.md`, a language × (kept, rejected per reason) table.
    2. Then, for each target language, takes up to `per_language` Python problems, in seeded order, whose translation id is not yet in the file.
    3. Generates in chunks of `chunk_size` (n=1), checks each translation, and appends the accepted ones after each chunk.
    4. A `None` (cut-off) reply is rejected as `"truncated"`, and an unparsable one as `"unparsable"`.
    5. `EmptyStageError("no problems: check problems.sets")` when no Python problem survives.
  - CLI `problems`:
    1. Loads the config.
    2. For the docker backend, runs the `docker_available` and `missing_images` checks (the image list covers python plus `cfg.problems.languages`).
    3. Builds the engine from `cfg.problems.engine`: `vllm_chat` or `hf_chat` with `adapter=None`.
    4. `ImportError` → exit 1 with `pip install -r finetune/requirements-train.txt`.
    5. Prints the report table and the `report.md` path.
- [ ] **Step 1: Write the failing tests** (fake `generate` and a fake backend that decides by markers):
  - `test_parse_translation_four_blocks`, `test_parse_translation_missing_block_is_none`
  - `test_check_accepts_good`
  - `test_check_rejects_reference_failed`
  - `test_check_rejects_wrong_passed`: vacuous tests, Review Focus 2
  - `test_check_rejects_wrong_error`
  - `test_run_problems_writes_python_then_translations`
  - `test_run_problems_counts_reasons`
  - `test_run_problems_resumes`: a fake generate raises on the 2nd chunk; the re-run generates only the missing translations, and there are no duplicate ids
  - `test_truncated_reply_rejected`
  - `test_problems_cli_without_docker_exits_1`
  - `test_hf_chat_tiny_returns_n` (importorskip `transformers`): 2 conversations with `n=3` give 3 strings or `None` each
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_translate.py tests/finetune/test_cli.py -q`. Expected: the new tests FAIL.
- [ ] **Step 3: Implement**, and add `problems` to `STAGES` after `sft`.
- [ ] **Step 4: Run** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest tests/finetune -q`. Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add the problems stage: translate Python problems and keep only execution-checked ones"`

### Task 4: `sample` stage

**Files:**
- Modify: `training/finetune/config.py`, `training/finetune/__main__.py`
- Create: `training/finetune/sample/__init__.py`, `training/finetune/sample/prompt.py`, `training/finetune/sample/stage.py`
- Test: `training/tests/finetune/test_sample.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `Problem`, `read_problems`, `ChatGenerate`, `vllm_chat`, `hf_chat`, `cfg.system_prompt`, `cfg.sft.lora_r`
- Produces:
  - `SampleConfig` (`cfg.sample`):

    | field | default |
    |---|---|
    | `n` | `8` |
    | `temperature` | `0.8` |
    | `top_p` | `0.95` |
    | `max_tokens` | `1024` |
    | `engine: "vllm" \| "hf"` | `"vllm"` |
    | `adapter: str \| None` | `None`, meaning `work_dir/sft/adapter` |
    | `max_problems: int \| None` | `None` |
    | `chunk_size` | `256` problems |
    | `tensor_parallel_size` | `1` |
    | `max_model_len` | `4096` |
    | `gpu_memory_utilization` | `0.9` |
    | `seed` | `1234` |

    `n ≥ 2`, because a pair needs two answers.
  - `build_messages(problem: Problem, system_prompt: str) -> list[dict]` returns `[system, user]`. The user message is `problem.prompt`, plus a blank line, plus `SAMPLE_RULES` filled in:
    - the language display name
    - the signature line when `problem.signature` is set, otherwise "use the function name `<entry_point>`" when that is set
    - "Put the whole solution in one ```<tag> code block. Do not write a main function, example usage, or code that reads input."

    `user_message(problem) -> str` returns that user text.
  - `run_sample(cfg, generate: ChatGenerate) -> SampleReport(problems: int, done_before: int, written: int, truncated: int)`:
    1. Reads `work_dir/problems/problems.jsonl` (missing → `EmptyStageError("run the problems stage first: <path> not found")`).
    2. Skips problems that already have any row in `work_dir/sample/samples.jsonl`.
    3. Processes the rest in chunks, appending after each chunk the rows `{"id": f"{problem.id}:s{k}", "problem_id", "language", "prompt": user_message(problem), "response", "tests"}`. This is plan 3's contract, unchanged.
    4. A `None` reply is not written; it is counted in `truncated`.
    5. A missing adapter dir → `EmptyStageError("run the sft stage first: <path> not found")`.
  - CLI `sample`: builds the engine from `cfg.sample.engine` with the adapter, catches `ImportError`, `EmptyStageError` and `ConfigError` → exit 1, and prints the counts.
- [ ] **Step 1: Write the failing tests:**
  - `test_messages_have_system_and_rules`: for a Java problem with a signature, the user text contains the signature, "```java" and "Do not write a main function"
  - `test_messages_entry_point_fallback`
  - `test_sample_rows_match_execute_contract`: the keys equal `{"id","problem_id","language","prompt","response","tests"}`, and `run_execute` with `FakeBackend` accepts them
  - `test_sample_skips_truncated`
  - `test_sample_resumes_by_problem`
  - `test_sample_requires_problems`, `test_sample_requires_adapter`
  - `test_config_sample_n_at_least_2`
  - `test_sample_cli_tiny` (importorskip `transformers`/`peft`): the tiny config with `sample: {engine: hf, n: 2, max_tokens: 16}`, a tiny LoRA adapter saved into `work/sft/adapter` by a fixture, and two problems → exit 0 and 4 or fewer rows
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_sample.py tests/finetune/test_cli.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the whole suite. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add the sample stage: n answers per problem from the SFT adapter"`

### Task 5: Building pass/fail pairs

**Files:**
- Modify: `training/finetune/config.py`
- Create: `training/finetune/dpo/__init__.py`, `training/finetune/dpo/pairs.py`
- Test: `training/tests/finetune/test_pairs.py`

**Interfaces:**
- Consumes: `samples.jsonl`, `results.jsonl` (plan 3), `Problem`, `build_messages`
- Produces:
  - `DpoConfig` (`cfg.dpo`):

    | field | default |
    |---|---|
    | `pairs_per_problem` | `2` |
    | `val_fraction` | `0.05` |
    | `beta` | `0.1` |
    | `learning_rate` | `5e-6` |
    | `epochs` | `1.0` |
    | `batch_size` | `2` |
    | `grad_accum` | `8` |
    | `max_length` | `2048` |
    | `warmup_ratio` | `0.1` |
    | `logging_steps` | `10` |
    | `eval_steps` | `200` |
    | `save_steps` | `200` |
    | `save_total_limit` | `2` |
    | `bf16` | `True` |
    | `quantize_4bit` | `False` |
    | `max_steps` | `-1` |
    | `seed` | `1234` |

    The same validation rules as `TrainConfig` apply where the fields match.
  - `CHOSEN = {"pass"}`, `REJECTED = {"fail", "timeout", "no_code"}`.
  - `PairReport(problems: int, mixed: int, all_pass: int, all_fail: int, no_usable: int, pairs_train: int, pairs_val: int, by_language: dict[str, dict[str, int]])`.
  - `build_pairs(cfg) -> PairReport`:
    1. Joins samples and results by `id`. A sample with no result is ignored and counted; `EmptyStageError` if `results.jsonl` is missing: "run the execute stage first".
    2. Groups the rows by `problem_id`.
    3. Drops duplicate response texts (whitespace-normalised) within each group.
    4. From each problem with both chosen and rejected answers, makes up to `pairs_per_problem` pairs. It picks distinct chosen and rejected answers with a seeded RNG, cycling when one side is short.
    5. Splits train and val by problem id (seeded, `val_fraction`, at least 1 val problem when there are ≥ 2 mixed problems).
    6. Writes `work_dir/dpo/pairs_train.jsonl` and `pairs_val.jsonl`. Each row is `{"id", "problem_id", "language", "prompt": [system, user], "chosen": [{"role":"assistant","content":…}], "rejected": [...]}`.
    7. Writes `pairs_report.json` and `pairs_report.md` per language (problems, mixed, all pass, all fail, pairs, sample pass rate).
    8. `EmptyStageError("no pairs: every problem was all-pass or all-fail")` when there are no pairs.

    `prompt` is rebuilt as `[{"role":"system","content":cfg.system_prompt},{"role":"user","content":sample["prompt"]}]`.
- [ ] **Step 1: Write the failing tests:**
  - `test_pairs_from_mixed_problem`
  - `test_all_pass_and_all_fail_give_no_pairs`
  - `test_error_never_rejected`: the only non-pass answer is `error`, so there is no pair
  - `test_no_code_and_timeout_can_be_rejected`
  - `test_identical_texts_not_paired`
  - `test_pairs_per_problem_cap`
  - `test_val_split_by_problem`: no `problem_id` appears in both files
  - `test_deterministic_with_seed`
  - `test_missing_results_raises`
  - `test_pair_rows_are_trl_conversational`: `trl.data_utils.is_conversational(row)` holds, with importorskip `trl`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_pairs.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Build DPO pairs from execution results"`

### Task 6: DPO training and the `dpo` stage

**Files:**
- Create: `training/finetune/dpo/train.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_dpo_train.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `build_pairs`, `RunStateError`, and `load_model(base_model: str, *, bf16: bool, quantize_4bit: bool, seed: int)`. That function is factored out of `sft/train.py`'s `load_base`, which becomes a one-line wrapper `load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=cfg.sft.quantize_4bit, seed=cfg.sft.seed)`, so SFT's tests and their monkeypatch of `load_base` stay unchanged.
- Produces:
  - `DpoReport(pairs_train: int, pairs_val: int, train_loss: float | None, eval_loss: float | None, reward_accuracy: float | None, adapter: Path)`.
  - `build_dpo_trainer(cfg, train_path, val_path)`:
    1. Loads the base, then `PeftModel.from_pretrained(base, work_dir/sft/adapter, is_trainable=True)`.
    2. Builds `DPOTrainer(model=peft_model, ref_model=None, args=DPOConfig(...), train_dataset, eval_dataset, processing_class=tokenizer)`. TRL then adds the frozen `"ref"` adapter.
    3. Its `DPOConfig` takes `beta`, `max_length`, lr, steps, `bf16` and `seed` from `cfg.dpo`; `output_dir` is `work_dir/dpo/checkpoints`; and it uses `report_to=[]`, `activation_checkpointing` when on CUDA, and a float `warmup_steps` = ratio (the same rulings as SFT).
  - `run_dpo(cfg, resume: bool) -> DpoReport`:
    1. Missing `work_dir/sft/adapter` → `EmptyStageError("run the sft stage first: <path> not found")`.
    2. Calls `build_pairs(cfg)`.
    3. Old checkpoints without `--resume` → `RunStateError`, with the same message pattern as SFT.
    4. Trains and saves the adapter to `work_dir/dpo/adapter`.
    5. Writes `work_dir/dpo/report.json` with the losses and the final `eval_rewards/accuracies` when logged.
  - CLI `dpo` with `--resume`: the same error handling as `_sft`, printing the pair counts, losses and adapter path.
- [ ] **Step 1: Write the failing tests** (importorskip `trl`; the tiny model; a fixture saves a fresh tiny LoRA SFT adapter, and pairs are written through fake samples and results):
  - `test_dpo_trains_on_tiny`: `max_steps: 2`, an adapter dir with `adapter_config.json`, `report.json` with `pairs_train ≥ 1`
  - `test_dpo_adapter_differs_from_sft`: at least one LoRA tensor changed
  - `test_dpo_reference_is_frozen_copy`: the trainer's model has a `"ref"` adapter, and its weights equal the SFT adapter's after training
  - `test_dpo_requires_sft_adapter`
  - `test_dpo_old_checkpoints_need_resume`
  - `test_dpo_resume_continues`
  - CLI `test_dpo_cli_tiny` → exit 0
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_dpo_train.py tests/finetune/test_cli.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest tests/finetune -q` with the training venv, and `python -m pytest -q` with the light venv. Expected: all pass, and the DPO tests skip in the light venv.
- [ ] **Step 5: Commit** `git commit -m "Add the dpo stage: continue the SFT adapter with DPO against a frozen copy"`

### Task 7: Configs, docs, CI

**Files:**
- Modify: `training/finetune/configs/spark.yaml`, `training/finetune/configs/tiny.yaml`, `training/finetune/README.md`, `training/README.md`, `.github/workflows/finetune-tests.yml`, `training/finetune/requirements-train.txt` (if vLLM LoRA needs nothing new, leave it)

- [ ] **Step 1: spark.yaml.**
  - `problems.sets`, each with `# verify on huggingface.co: split, field names, license` above it:
    - `OpenCoder-LLM/opc-sft-stage2`, subset `educational_instruct`, split `train`, license `mit`, fields `{prompt: instruction, tests: testcase, entry_point: entry_point, reference: code}`
    - `TIGER-Lab/AceCode-87K`, split `train`, license `mit`, fields `{prompt: question, tests: test_cases}`
  - `problems.languages`: the 16 non-Python runner languages.
  - The `sample` and `dpo` sections use the defaults above, with Bangla comments on what to change for Flow: `dpo.quantize_4bit: true` and `sample.tensor_parallel_size`.
- [ ] **Step 2: tiny.yaml.** Add `problems: {engine: hf, languages: [javascript], per_language: 2}`, `sample: {engine: hf, n: 2, max_tokens: 16}` and `dpo: {max_steps: 2, bf16: false, batch_size: 1, grad_accum: 1, max_length: 256}`. Then `python -c "from finetune.config import load_config; load_config('finetune/configs/tiny.yaml'); load_config('finetune/configs/spark.yaml')"` must run without errors.
- [ ] **Step 3: README** (`finetune/README.md`).
  - Stage table: `problems`, `sample` and `dpo` marked ✅ (GPU and Docker).
  - A section "সমস্যা, নমুনা আর DPO" covering:
    - the order `sft → problems → sample → execute → dpo`, with one command each
    - how translations are checked (reference must pass, wrong must fail)
    - why answers are run as separate files
    - which answers become "rejected"
    - resuming after a crash
    - that `dpo/adapter` is the whole adapter (SFT + DPO) on top of base
    - that nothing has been run on a real GPU yet

  `training/README.md` roadmap step 6 now says that the code for DPO has been written and that it has not yet been run on a GPU.
- [ ] **Step 4: CI.** No new job: `train-tests` already installs TRL and runs the whole suite, so the DPO tests run there. The `sandbox-tests` job now runs `test_backend.py` and `test_harness.py` with `ILMA_DOCKER_TESTS=1`. Add Docker-gated `test_chat_answer_passes_docker[<lang>]` to `test_harness.py` for all 8 `CHAT_CASES`.
- [ ] **Step 5: Verify.** Run `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest -q` (training venv) and `python -m pytest -q` (light venv). Expected: all pass, and nothing is left in `docker ps -a --filter name=ilma-sbx-`.
- [ ] **Step 6: Commit** `git commit -m "Configure and document problems, sample and dpo"`
