# Ilma Fine-tune: Eval and Release Gate — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `eval` stage. It measures base, SFT and DPO models on benchmarks with tests, on a Bangla question set and on held-out loss per language, then decides the release gate that `export` (plan 6) will obey.

**Architecture:**

- **Benchmarks** (HumanEval+, MBPP+, MultiPL-E) are loaded into `BenchProblem`s.
- **Answers:** each model answers greedily (pass@1). The answer becomes a whole program, `prompt + completion + tests`, the way the benchmarks expect. It runs as a single file in plan 3's sandbox, through a new "whole program" harness.
- **Loss:** per-language loss on `data/val.jsonl` comes from one HF model, switching adapters.
- **Gate:** `gate.json` records whether the final model (DPO, or SFT if there is no DPO) beats base on average without dropping any measured row by more than the limit.

**Tech Stack:** Python 3.10+, vLLM with LoRA (GPU), transformers + PEFT (loss, and the CPU tests), plan 3's sandbox, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md`, sections 2 (goals and failures), 5.1 (`eval` writes `report.md` and `scores.json`), 5.5 (benchmarks, Bangla, loss, gate), 5.8 (the tiny full run) and 7 (gate limit 2 points, Bangla draft by the builder). Previous plans: `…-data-pipeline.md`, `…-sft.md`, `…-sandbox.md`, `…-dpo.md`.

Verified on this machine:

- Go: one `main_test.go` with `package main` and a `TestX` function → `go test -vet=off .` passes, and fails for a wrong answer.
- Java: MultiPL-E's `class Problem` with its own `main`, plus a `Main.java` that calls `Problem.main(args)`, compiles and runs. **But** MultiPL-E tests use `assert`, and a wrong answer exits 0 unless Java runs with `-ea`. The Java runner gets `-ea`.
- Rust: MultiPL-E's `fn main` with `assert_eq!`, plus an appended `#[test] fn ilma() { main() }`, built with the existing `--test` command, exits 101 for a wrong answer.
- Swift: `swiftc -O` turns `assert` off, and MultiPL-E Swift tests use `assert`. The Swift runner switches to `-Onone`.

**Decisions this plan makes where the spec is silent or would not work as written:**

1. **Benchmarks get their own config list, `eval.benchmarks`, in a new format `benchmark`.** It is separate from `eval_sets`, which only feeds contamination and has no test fields. Every benchmark's `hf_id` must also be in `eval_sets`, so it is always kept out of training; otherwise it is a `ConfigError`.
2. **Answers become whole programs, as each benchmark defines them**, not our separate-file harness: MultiPL-E tests call the function unqualified from inside the same class or file. Chat answers usually repeat the whole function, so the completion is the part after the prompt's last line (the function header), cut at the benchmark's `stop_tokens`. The scores are for comparing base, SFT and DPO, which all get the same treatment; they are not meant to match public leaderboards.
3. **Infrastructure errors are never scored.** Same rule as `problems`: they are not recorded, they are retried on the next run, and more than half of a chunk failing this way aborts the stage. A reference self-check runs before any model: HumanEval+/MBPP+ canonical solutions must pass at `gate.reference_min_pass` (0.95). If they do not, the harness or the image is broken (for example, a missing numpy), and eval stops instead of scoring every model low.
4. **Gate rows:** every benchmark × language row with at least `gate.min_problems` problems, plus `bangla`. The rules:
   - The final model's average over these rows must be strictly higher than base's by more than `gate.min_avg_gain` (0.0).
   - No row may drop more than `gate.max_drop_points` (2.0) percentage points.
   - For loss, no language with at least `gate.min_loss_rows` (20) validation rows may rise more than `gate.max_loss_increase` (0.05 nats).
5. **`eval` exits 0 when the gate passes, 3 when it fails** (the report is still written), and 1 on errors.
6. **The tiny full run of spec 5.8** is one pytest test, `test_tiny_full_run`. It uses fake Hugging Face loaders and scripted generation for `problems` and `sample`, because a random model never writes a passing answer. It also uses real tiny SFT/DPO training, the local sandbox and a real `eval` loss pass. It runs in the `train-tests` CI job.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run from `training/`. CLI: `python -m finetune <stage> --config <yaml>`.
- After this plan, only `export` still exits 2 with `stage 'export' is not implemented yet`.
- Heavy imports (`torch`, `transformers`, `trl`, `peft`, `vllm`, `datasets`) only inside functions; the light test venv (no torch) must pass, and those tests skip with `pytest.importorskip`.
- No network in tests: Hugging Face access, model calls and code runs are injected (`loader`, `ChatGenerate`, `Backend`).
- Every setting lives in YAML under `eval:` and `eval.gate:`. Spark defaults are in `configs/spark.yaml`, with `# verify on huggingface.co` above each dataset.
- Spec 5.5: pass@1, with greedy decoding (temperature 0, n = 1).
- Spec 5.5 / 7: the gate limit starts at 2 points and lives in config.
- Spec 2: eval questions never reach training (see decision 1).
- Every long GPU step appends its results in chunks and can be resumed; a re-run skips ids already written.
- Language names are canonical (`finetune.data.languages.canonical`).
- A Hugging Face token comes only from the environment. Bangla prose in comments and docs; English identifiers.

## Review Focus

1. **A correct chat answer to a MultiPL-E prompt** (whole function repeated, other indentation, an extra closing brace or class, a `main`) passes, and a wrong one fails, in every local language. → Task 2, `test_completion_cases_local`.
2. **A broken harness or image** (canonical solutions failing) stops eval with an error before any model runs, and does not quietly score every model at 0. → Task 3, `test_reference_check_aborts`.
3. **A crash in the middle of eval** → a re-run does not generate or run finished answers again, and infrastructure `error`s are retried, never counted as failures. → Task 3.
4. **A missing SFT or DPO adapter, a language with no runner (Lua, D, Racket, Scala), or a row with too few problems** → reported as "not measured". It neither crashes the stage nor counts in the gate. → Tasks 3 and 6.
5. **The gate passes on average while one language drops 3 points** → the gate fails and names the row. → Task 6, `test_gate_fails_on_one_language_drop`.

---

## File Structure

| File | Responsibility |
|---|---|
| `finetune/config.py` | + `EvalConfig`, `GateConfig`; `DatasetSpec.format` gains `"benchmark"` |
| `finetune/eval/bench.py` | `BenchProblem`, `load_benchmarks` |
| `finetune/sandbox/harness.py` | + `assemble_whole`, `run_whole` (single-file programs) |
| `finetune/sandbox/runners.py` | Java `-ea`, Swift `-Onone` |
| `finetune/eval/program.py` | `eval_messages`, `completion` (answer → completion) |
| `finetune/eval/passk.py` | `check_references`, `run_pass_at_1` (generate + run, resumable), `RowScore` |
| `finetune/generate.py` | + `vllm_multi` (one base model, a LoRA per model name) |
| `finetune/eval/bangla_set.jsonl` | the Bangla question set (first draft, 100 questions) |
| `finetune/eval/bangla.py` | `load_bangla_set`, `score_bangla` |
| `finetune/eval/loss.py` | `language_losses` |
| `finetune/eval/gate.py` | `GateResult`, `decide`, `write_report`, `read_gate` |
| `finetune/eval/stage.py` | `run_eval` |
| `finetune/__main__.py` | `eval` CLI |

---

### Task 1: Eval config and benchmark loading

**Files:**
- Modify: `training/finetune/config.py`
- Create: `training/finetune/eval/__init__.py`, `training/finetune/eval/bench.py`
- Test: `training/tests/finetune/test_eval_bench.py`, `training/tests/finetune/test_config.py`

**Interfaces:**
- Consumes: `DatasetSpec`, `iter_rows(spec, loader)` from `finetune/data/sources.py`, `canonical`.
- Produces:
  - `GateConfig(max_drop_points: float = 2.0, min_avg_gain: float = 0.0, max_loss_increase: float = 0.05, min_loss_rows: int = 20, min_problems: int = 20, reference_min_pass: float = 0.95)`
  - `EvalConfig`, as `Config.eval`, read from YAML key `eval`. Fields:
    - `benchmarks: list[DatasetSpec] = []`
    - `models: list[str] = ["base", "sft", "dpo"]`
    - `max_problems: int | None = None` (per row)
    - `max_tokens: int = 1024`
    - `engine: "vllm" | "hf" = "vllm"`
    - `tensor_parallel_size: int = 1`
    - `max_model_len: int = 4096`
    - `gpu_memory_utilization: float = 0.9`
    - `chunk_size: int = 256`
    - `bangla_set: Path | None = <package>/eval/bangla_set.jsonl`; a relative path is resolved like `work_dir`
    - `loss_max_rows: int = 200` (per language)
    - `loss_batch_size: int = 4`
    - `gate: GateConfig`
    - `seed: int = 1234`
  - `BenchProblem(id: str, bench: str, language: str, prompt: str, tests: str, entry_point: str | None, reference: str | None, stop_tokens: list[str])`, frozen.
  - `load_benchmarks(cfg, loader) -> list[BenchProblem]`.
    - `bench` is `spec.name`, or `f"{spec.name}:{subset}"` when the spec has subsets.
    - The id is `iter_rows`' row id.
    - The language comes from `fields["language"]` when mapped; otherwise from the subset's suffix after the last `-`; otherwise `python`. Each is passed through `MULTIPLE_LANGS` (`cpp→c++, cs→c#, go_test.go→go, jl→julia, js→javascript, pl→perl, rb→ruby, rkt→racket, rs→rust, sh→shell, ts→typescript`), then `canonical`.
    - A list in `tests` is joined with newlines, and a JSON string in `stop_tokens` is parsed.
    - Rows missing a prompt or tests are skipped and counted in a log line.
    - Applies `max_problems` per bench × language, after sorting by id.
- [ ] **Step 1: Write the failing tests.**
  - `test_eval_config_defaults_and_gate`: an `eval:` section with `gate: {max_drop_points: 3}` loads; `cfg.eval.gate.max_drop_points == 3`; `models` defaults to the three names.
  - `test_benchmark_must_be_decontaminated`: a benchmark whose `hf_id` is not in `eval_sets` → `ConfigError` mentioning `eval_sets`.
  - `test_unknown_eval_model_rejected`: `models: [base, big]` → `ConfigError`.
  - `test_load_python_benchmark`: a fake HumanEval+ row `{prompt, test, entry_point, canonical_solution}` becomes a `BenchProblem` with language `python`, reference set and `stop_tokens == []`.
  - `test_load_multipl_e_language_from_subset`: subsets `humaneval-cpp` and `humaneval-rs` → languages `c++` and `rust`; bench `multipl-e:humaneval-cpp`; stop tokens parsed from a list and from a JSON string.
  - `test_max_problems_per_row`: 5 rows with `max_problems: 2` → 2 problems, the two lowest ids.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_bench.py tests/finetune/test_config.py -q`. Expected: FAIL (no `finetune.eval`).
- [ ] **Step 3: Implement.** Validation: `models` ⊆ {base, sft, dpo} and non-empty; `0 < reference_min_pass ≤ 1`; positive ints; `engine` in {vllm, hf}.
- [ ] **Step 4: Run** the same command, then the whole suite in both venvs. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add eval config and load test-backed benchmarks"`

### Task 2: Whole programs: harness and completion

**Files:**
- Modify: `training/finetune/sandbox/harness.py`, `training/finetune/sandbox/runners.py`
- Create: `training/finetune/eval/program.py`
- Test: `training/tests/finetune/test_eval_program.py`, `training/tests/finetune/test_runners.py`

**Interfaces:**
- Consumes: `RUNNERS`, `_MARKER_LINE`/`needs_marker`, `extract_code`, `DISPLAY_NAMES`, `fence_tag`, `BenchProblem`.
- Produces:
  - `assemble_whole(language, program, tests, marker=None) -> dict[str, str]`: one source file named for the existing runner command, holding `program + "\n" + tests` (with the marker line after the tests where `needs_marker`). Plus these wrappers:
    - java: `Problem.java`, plus `Main.java` calling `Problem.main(args)`
    - c#: `Program.cs`, plus `IlmaTests.cs` calling `Problem.Main(args)`
    - go: the whole program in `main_test.go`, with its `package` line replaced by `package main`
    - rust: `main.rs`, plus `#[test] fn ilma_whole() { main() }` appended
    - python: everything in `main.py` (not split)
    - the rest: the `_APPEND` file names, `main.php` (with the `<?php` normalising), `main.c`, `main.cpp`, `main.dart`
  - `run_whole(backend, runner, program, tests) -> RunResult`: same marker rule as `run_tests`.
  - `runners.py`: Java command `… && java -ea -cp out Main`; Swift `swiftc -Onone -o main main.swift && ./main`.
  - `eval_messages(problem, system_prompt) -> list[dict]`. The user message says: complete this `{DISPLAY_NAMES[lang]}` function, keep its signature, return the whole function in one ```` ```{fence_tag} ```` block, no tests or `main`. The prompt follows in a fenced block.
  - `completion(problem, response) -> str | None`:
    - `extract_code`; returns None when there is no code.
    - **Python:** if the code defines `def {entry_point}`, the program is `prompt + "\n\n" + code` (the docstring-only stub from the prompt is overridden). Otherwise the code is the function body, appended directly.
    - **Other languages:**
      1. Find the prompt's last non-empty line, stripped, among the code's stripped lines. If found, the completion is everything after it; otherwise it is the whole code.
      2. Cut at the earliest of `problem.stop_tokens`.
      3. The program is `prompt + completion`.
    - Returns the program (without tests).
- [ ] **Step 1: Write the failing tests.**
  - `test_assemble_whole_files`: the file names for java (`Problem.java`, `Main.java`), go (`main_test.go`, starting `package main`), rust (ends with the `ilma_whole` test), python (`main.py` only, ending with the marker line when a marker is given).
  - `test_java_and_swift_keep_asserts`: the Java command contains `java -ea`; the Swift command contains `-Onone` and not ` -O `.
  - `test_completion_python_full_function_and_body`: a full `def add` answer and a body-only answer both give programs that, with HumanEval-style `def check(candidate)` tests plus `check(add)`, pass on LocalBackend. A wrong answer fails.
  - `test_completion_cases_local[lang]`, parametrized over python, javascript, typescript, java, c++, go, rust, php, ruby, perl, shell, skipping when the tool is missing. Each case is a MultiPL-E-style triple (prompt ending in the open header, tests, stop tokens), written into `tests/finetune/eval_cases.py`. A correct chat answer repeats the whole function; a wrong chat answer returns a constant. `run_whole(completion(...))` gives pass for the correct one and fail for the wrong one. At least one case uses 2-space indentation where the dataset's stop token expects 4, and one answer adds a trailing `main`.
  - `test_completion_no_code_is_none`.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_program.py tests/finetune/test_runners.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** When a MultiPL-E case fails because of indentation, also try the stop tokens with their leading whitespace normalised, before giving up. Record any further rule in the ledger.
- [ ] **Step 4: Run** the same command, then the whole suite in both venvs with `ILMA_UNSAFE_LOCAL_SANDBOX=1`. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Build whole benchmark programs from chat answers"`

### Task 3: pass@1: generate, run, resume

**Files:**
- Create: `training/finetune/eval/passk.py`
- Modify: `training/finetune/generate.py`
- Test: `training/tests/finetune/test_eval_passk.py`

**Interfaces:**
- Consumes: `BenchProblem`, `eval_messages`, `completion`, `run_whole`, `runner_for`, `ChatGenerate`, `repair_tail`, `prompt_fits`.
- Produces:
  - `RowScore(passed: int, total: int, measured: bool)`, with property `score` = 100·passed/total (0 when `total` is 0).
  - `row_key(problem) -> str` = `f"{bench}/{language}"`.
  - `check_references(cfg, problems, backend) -> dict[str, float]`: pass rate per row, over problems that have a reference. If any rate is below `gate.reference_min_pass`, it raises `RuntimeError("benchmark references fail …: the harness or an image is broken")`. Sandbox errors also raise, telling the user to rerun.
  - `run_pass_at_1(cfg, problems, generate: ChatGenerate, model: str, backend) -> dict[str, RowScore]`:
    - writes `eval/<model>/answers.jsonl` (`{id, row, response}`) and `eval/<model>/results.jsonl` (`{id, row, status}`), both resumable by id
    - problems whose language has no runner become `measured=False` rows and are never generated
    - a `None` reply (cut off or too long) counts as a failed answer
    - an `error` status is not written; more than half of a chunk being errors raises `RuntimeError` mentioning the sandbox
    - rows with fewer than `gate.min_problems` problems are `measured=False`
  - `vllm_multi(model, *, adapters: dict[str, Path | None], lora_rank, max_tokens, tensor_parallel_size, max_model_len, gpu_memory_utilization, seed) -> dict[str, ChatGenerate]`: one `LLM` with `enable_lora` when any adapter is set, greedy `SamplingParams(temperature=0, n=1)`, the over-long prompt filter, and one `LoRARequest` per named adapter (base uses none).
- [ ] **Step 1: Write the failing tests** (fake generate replying with a scripted answer per prompt; a fake backend that passes when the program contains `RIGHT` and echoes the files as stdout):
  - `test_pass_at_1_scores_rows`
  - `test_unsupported_language_not_measured` (a `lua` row)
  - `test_small_row_not_measured`
  - `test_pass_at_1_resumes` (generate raises on the 2nd chunk; the re-run generates only the rest and runs nothing twice)
  - `test_sandbox_error_retried`
  - `test_truncated_reply_counts_as_fail`
  - `test_reference_check_aborts`
  - `test_reference_check_passes`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_passk.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** Generation and running are chunked like `sample` and `execute`. Results run in a `ThreadPoolExecutor(cfg.sandbox.workers)`.
- [ ] **Step 4: Run** the suite in both venvs. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Score pass@1 per benchmark and language, resumable"`

### Task 4: The Bangla set and its score

**Files:**
- Create: `training/finetune/eval/bangla_set.jsonl`, `training/finetune/eval/bangla.py`
- Test: `training/tests/finetune/test_eval_bangla.py`

**Interfaces:**
- Consumes: `bangla_ratio` (`finetune/bangla/check.py`), `cfg.bangla.min_bangla_ratio`, `extract_code`, `run_tests` (the separate-file harness, because these are our own tests), `ChatGenerate`.
- Produces:
  - `BanglaQuestion(id, kind: "write" | "explain" | "error", language, question, tests: str | None)`
  - `load_bangla_set(path) -> list[BanglaQuestion]`: rejects duplicate ids or unknown kinds with `ConfigError`.
  - `score_bangla(cfg, generate, model, backend) -> tuple[RowScore, dict]`:
    - writes `eval/<model>/bangla.jsonl`, resumable
    - an answer is good when `bangla_ratio(answer) >= min_bangla_ratio`, and its code passes `tests` when the question has tests
    - the dict holds `bangla_ok` and `tests_ok` counts for the report
    - with no set (`bangla_set: null`) the row is `measured=False`
- **The set (first draft, written by the builder, per spec 7):** 100 questions in Bangla:
  - 40 `write` questions with tests: 20 Python, 10 JavaScript, 5 Java, 5 C++, written in the harness conventions from `sandbox_cases.py`
  - 30 `explain` questions: a short snippet in various languages, asking what it does or why
  - 30 `error` questions: a snippet plus its error message, asking what is wrong and how to fix it

  Every test-backed question is checked by running a hand-written correct solution with `run_tests` on LocalBackend in a test. Solutions live only in the test file, never in the set.
- [ ] **Step 1: Write the failing tests:**
  - `test_bangla_set_is_valid` (100 rows, unique ids, kinds 40/30/30, every question at least 0.5 Bangla by `bangla_ratio`)
  - `test_bangla_tests_pass_with_reference` (local, skips missing tools)
  - `test_score_counts_bangla_and_tests`
  - `test_english_answer_not_good`
  - `test_no_set_not_measured`
  - `test_bangla_resumes`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_bangla.py -q`. Expected: FAIL.
- [ ] **Step 3: Write the set and implement.**
- [ ] **Step 4: Run** the suite in both venvs. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add the Bangla eval set and score answers for Bangla and correctness"`

### Task 5: Held-out loss per language

**Files:**
- Create: `training/finetune/eval/loss.py`
- Test: `training/tests/finetune/test_eval_loss.py`

**Interfaces:**
- Consumes: `load_model` (`sft/train.py`), `to_prompt_completion` / `load_rows` (`sft/convert.py`), `work_dir/data/val.jsonl`.
- Produces: `language_losses(cfg, adapters: dict[str, Path | None]) -> dict[str, dict[str, tuple[float, int]]]`, model → language → (mean answer-token NLL, rows).
  - The base is loaded once (`load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=False, seed=cfg.eval.seed)`).
  - Each named adapter is loaded with `PeftModel.load_adapter(path, adapter_name=name)` and `set_adapter`; base runs under `disable_adapter()`.
  - At most `loss_max_rows` rows per language (the first by id), in batches of `loss_batch_size`.
  - Loss counts only completion tokens, and is token-weighted within a language.
  - `torch.no_grad()`; `eval/loss.json` is written.
- [ ] **Step 1: Write the failing tests** (importorskip `peft`; tiny model; val rows in two languages; a tiny adapter fixture):
  - `test_losses_per_language` (both languages present, rows counted, finite positive losses)
  - `test_zero_adapter_equals_base` (a fresh LoRA adapter, B=0, gives the same loss as base within 1e-5)
  - `test_prompt_tokens_not_counted` (changing only the prompt text keeps the count of scored tokens)
  - `test_loss_max_rows`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_loss.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the suite in both venvs. Expected: PASS, and skipped in the light venv.
- [ ] **Step 5: Commit** `git commit -m "Measure held-out loss per language for base and adapters"`

### Task 6: Gate, report and the `eval` stage

**Files:**
- Create: `training/finetune/eval/gate.py`, `training/finetune/eval/stage.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_eval_gate.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: everything above; `_docker_ready`; `make_backend`; `EmptyStageError`.
- Produces:
  - `GateResult(passed: bool, final_model: str, base_avg: float, final_avg: float, reasons: list[str])`
  - `decide(scores: dict[str, dict[str, RowScore]], losses: dict[str, dict[str, tuple[float, int]]], gate: GateConfig, final_model: str) -> GateResult`
    - Uses only rows measured for both base and the final model.
    - Every failed rule adds a reason naming the row or language and the numbers.
    - No comparable rows → not passed, reason "nothing measured".
  - `write_report(cfg, scores, losses, gate_result, extra)`. It writes `eval/scores.json`, `eval/gate.json` (`asdict(GateResult)`) and `eval/report.md`, where `report.md` has:
    - a row table with base | sft | dpo, plus Δ vs base for the final model
    - a "not measured" list
    - a loss table
    - the Bangla counts
    - the gate verdict and reasons first
  - `read_gate(cfg) -> GateResult | None`, for plan 6.
  - `run_eval(cfg, loader, backend, generators: dict[str, ChatGenerate]) -> GateResult`:
    1. Adapters: `sft` = `work_dir/sft/adapter`, `dpo` = `work_dir/dpo/adapter`; models in `cfg.eval.models` without their adapter are skipped with a log line.
    2. The final model is `dpo` if evaluated, else `sft`; with neither → `EmptyStageError("run the sft stage first …")`.
    3. Then `load_benchmarks`, `check_references`, then per model `run_pass_at_1` + `score_bangla`, then `language_losses`, `decide` and `write_report`.
  - CLI `eval`:
    - builds `vllm_multi` or, for `engine: hf`, one `hf_chat` per model
    - checks Docker for the benchmark languages that have runners
    - prints the verdict and the report path
    - exit 0 passed, 3 gate failed, 1 on errors (same exception list as `_problems`)
- [ ] **Step 1: Write the failing tests:**
  - `test_gate_passes_when_better_everywhere`
  - `test_gate_fails_on_one_language_drop` (average up, one row −3 points → fails, reason names the row)
  - `test_gate_fails_without_average_gain`
  - `test_gate_fails_on_loss_increase` (and ignores a language below `min_loss_rows`)
  - `test_unmeasured_rows_ignored`
  - `test_nothing_measured_fails`
  - `test_report_files_written` (`gate.json` round-trips through `read_gate`; `report.md` contains the verdict and each row)
  - `test_eval_skips_missing_dpo` (the final model becomes sft)
  - `test_eval_requires_an_adapter`
  - CLI `test_eval_cli_tiny_exit_code` (tiny, hf engine, a fake loader via monkeypatch, local sandbox; exit is 0 or 3 and `gate.json` exists)
  - `test_unimplemented_stage_exits_2`, now with `export`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_eval_gate.py tests/finetune/test_cli.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the suite in both venvs. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add the eval stage and release gate"`

### Task 7: Configs, docs, CI and the tiny full run

**Files:**
- Modify: `training/finetune/configs/spark.yaml`, `training/finetune/configs/tiny.yaml`, `training/finetune/README.md`, `training/README.md`, `.github/workflows/finetune-tests.yml`
- Test: `training/tests/finetune/test_full_run.py`

- [ ] **Step 1: spark.yaml `eval:`.**
  - `benchmarks`, each with `# verify on huggingface.co: split, field names` above it:
    - `evalplus/humanevalplus`, split `test`, fields `{prompt: prompt, tests: test, entry_point: entry_point, reference: canonical_solution}`
    - `evalplus/mbppplus`, split `test`, fields `{prompt: prompt, tests: test, reference: code}`
    - `nuprl/MultiPL-E`, the same 36 subsets as in `eval_sets`, split `test`, fields `{prompt: prompt, tests: tests, stop_tokens: stop_tokens}`
  - The gate defaults, with Bangla comments: 2 points, as spec 7 says, and "change after the first real run".
- [ ] **Step 2: tiny.yaml:** `eval: {engine: hf, max_tokens: 16, gate: {min_problems: 1, min_loss_rows: 1}}`. Both configs load.
- [ ] **Step 3: `test_full_run.py::test_tiny_full_run`** (importorskip `trl`; `ILMA_UNSAFE_LOCAL_SANDBOX=1`):
  - `run_data` with a fake loader, then `run_sft`
  - `run_problems` and `run_sample` with scripted `ChatGenerate`s, giving one right and one wrong Python answer per problem
  - `run_execute` on LocalBackend, then `run_dpo`
  - `run_eval` with a fake benchmark loader and `hf_chat` tiny generators

  Asserts: every stage's output file exists, `gate.json` exists, and `report.md` lists base, sft and dpo. The time budget is under 3 minutes on CPU.
- [ ] **Step 4: README** (`finetune/README.md`).
  - Stage table: `eval` ✅ (GPU and Docker).
  - Section "মূল্যায়ন আর release gate" covering:
    - the command, and what each benchmark measures
    - why the scores are for comparison and not for leaderboards
    - the Bangla set: the user should read it and correct it
    - the gate rules with the config keys
    - exit codes
    - the reference self-check
    - that it has not run on a GPU yet

  `training/README.md`: roadmap step 6 says eval is written.
- [ ] **Step 5: CI.** `train-tests` already runs the whole suite, so `test_tiny_full_run` runs there; add `nodejs` only if the job lacks it (Python is enough for the full run). `sandbox-tests` also runs `test_eval_program.py` with `ILMA_DOCKER_TESTS=1`. Add a Docker-gated `test_completion_cases_docker[lang]` over every `eval_cases` language.
- [ ] **Step 6: Verify.** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest -q` (training venv) and `python -m pytest -q` (light venv). Expected: all pass.
- [ ] **Step 7: Commit** `git commit -m "Configure and document eval, and add the tiny full run"`
