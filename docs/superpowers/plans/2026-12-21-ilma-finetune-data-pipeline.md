# Ilma Fine-tune: Package Foundation and Data Stage — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create the `finetune` Python package with its config and CLI, and a complete `data` stage that turns licensed code-instruction datasets into a clean, de-duplicated, decontaminated, language-balanced `sft.jsonl` + `val.jsonl` with a per-language report.

**Architecture:** A package at `training/finetune/` run as `python -m finetune <stage> --config <yaml>` from `training/`. The data stage is a chain of small pure modules (license, secrets, quality, dedup, contamination, language, mix) wired by `pipeline.run_data`. Dataset loading is injected (`loader`, `fetch_license`) so every test runs offline on CPU with fake rows; the real Hugging Face loader is used only on the GPU machine.

**Tech Stack:** Python 3.10+, PyYAML, datasketch (MinHash LSH), Hugging Face `datasets` + `huggingface_hub` (real loading only, imported lazily), pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md` (sections 5.1, 5.2, 5.8, 6 step 1–2).

**Scope of this plan:** spec work-order steps 1–2 except two pieces that need a GPU model or the sandbox and move to later plans: the Bangla explanation generation (SFT plan) and `problems.jsonl` with tests (sandbox/DPO plan). Later plans: (2) SFT, (3) sandbox + `execute`, (4) `sample` + DPO, (5) eval + gate, (6) export + GPU scripts. Each later plan extends the same CLI and the tiny end-to-end run.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run everything from `training/`.
- One CLI: `python -m finetune <stage> --config configs/<name>.yaml`. Stages not yet built exit with code 2 and the message `stage '<name>' is not implemented yet`.
- Every setting lives in YAML; Spark → Flow is a config change only.
- Allowed licenses (case-insensitive, compared after lower-casing): `mit`, `apache-2.0`, `bsd-2-clause`, `bsd-3-clause`, `cc-by-4.0`, `cc0-1.0`, `odc-by`, `unlicense`. Anything else stops the pipeline before any data is loaded.
- Cleaning order is fixed: license → secrets → quality → dedup (exact, then MinHash) → contamination → language → mix → split.
- No network in tests. `datasets` and `huggingface_hub` are imported only inside `hf_loader` / `hf_fetch_license`.
- No secrets in files: an HF token, if needed, comes from the `HF_TOKEN` environment variable.
- Code comments and user-facing docs follow the repo style: Bangla prose, English identifiers.

## Review Focus

1. **Rows with missing, null or non-string fields** (a dataset row without `response`, or `content: None`) → the row is skipped and counted under `skipped_malformed`, the run does not crash.
2. **Bangla and other non-ASCII text** → never rejected as "bad encoding", and MinHash still detects near-duplicate Bangla answers (tokenization must not be ASCII-only).
3. **License strings in other spellings** (`"MIT"`, `"Apache-2.0"`, `" mit "`) → accepted; a config license that differs from the dataset card's license → stops with both values in the message.
4. **Everything filtered out** (all rows drop, or a stage yields zero rows) → the run fails with a clear error naming the stage, instead of writing an empty `sft.jsonl`.
5. **Code-shaped false positives in secret scanning** (`password = os.getenv("DB_PASS")`, `api_key = "<YOUR_KEY>"`, `token = "xxxxxxxx"`) → kept; real-looking keys (`AKIA…`, `ghp_…`, `-----BEGIN RSA PRIVATE KEY-----`) → dropped.

---

## File Structure

| File | Responsibility |
|---|---|
| `training/finetune/__init__.py` | package marker, `__version__ = "0.1.0"` |
| `training/finetune/__main__.py` | argparse CLI, dispatches stages |
| `training/finetune/config.py` | YAML → dataclasses, validation |
| `training/finetune/data/__init__.py` | empty |
| `training/finetune/data/schema.py` | `Example`, JSONL read/write |
| `training/finetune/data/license.py` | allowlist + card check |
| `training/finetune/data/sources.py` | row → `Example` converters, `hf_loader`, `hf_fetch_license` |
| `training/finetune/data/secrets.py` | secret detection |
| `training/finetune/data/quality.py` | length / encoding / Python-parse checks |
| `training/finetune/data/dedup.py` | exact + MinHash dedup, shared tokenizer |
| `training/finetune/data/contamination.py` | n-gram overlap with eval sets |
| `training/finetune/data/languages.py` | canonical language names + aliases |
| `training/finetune/data/language.py` | detect an example's language |
| `training/finetune/data/mix.py` | per-language balancing |
| `training/finetune/data/pipeline.py` | `run_data` orchestration, report |
| `training/finetune/configs/spark.yaml` | real Spark config |
| `training/finetune/configs/tiny.yaml` | test config |
| `training/finetune/requirements.txt` | runtime deps |
| `training/tests/finetune/…` | one test file per module |
| `training/pytest.ini` | `testpaths = tests`, `pythonpath = .` |
| `.github/workflows/finetune-tests.yml` | runs pytest on push |
| `training/finetune/README.md` | Bangla how-to for the data stage |

---

### Task 1: Package, config and CLI skeleton

**Files:**
- Create: `training/finetune/__init__.py`, `training/finetune/__main__.py`, `training/finetune/config.py`, `training/finetune/configs/tiny.yaml`, `training/finetune/requirements.txt`, `training/pytest.ini`, `.github/workflows/finetune-tests.yml`
- Test: `training/tests/finetune/test_config.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) DatasetSpec(name: str, hf_id: str, split: str, license: str, format: Literal["messages","instruction","commit"], fields: dict[str,str] = {}, max_rows: int | None = None)`
  - `@dataclass(frozen=True) CleanConfig(min_chars: int = 20, max_chars: int = 20000, minhash_threshold: float = 0.85, minhash_perms: int = 128, contamination_ngram: int = 13)`
  - `@dataclass(frozen=True) MixConfig(cap_share: float = 0.25, min_examples: int = 2000, max_repeat: int = 3, val_fraction: float = 0.01, seed: int = 1234)`
  - `@dataclass(frozen=True) Config(name: str, base_model: str, work_dir: Path, datasets: list[DatasetSpec], eval_sets: list[DatasetSpec], clean: CleanConfig, mix: MixConfig, system_prompt: str)`
  - `load_config(path: str | Path) -> Config` — relative `work_dir` resolves against the YAML file's folder.
  - `ConfigError(ValueError)`
  - CLI `main(argv: list[str] | None = None) -> int`; stages `data, sft, sample, execute, dpo, eval, export`.

- [ ] **Step 1: Write failing tests**

`test_config.py`:
- `test_load_tiny_config`: `cfg = load_config("finetune/configs/tiny.yaml")`; `cfg.name == "tiny"`, `len(cfg.datasets) >= 1`, `cfg.mix.cap_share == 0.5`, `cfg.work_dir.is_absolute()`.
- `test_defaults_applied`: YAML with no `clean:` block → `cfg.clean.minhash_threshold == 0.85` and `cfg.clean.contamination_ngram == 13`.
- `test_unknown_format_rejected`: dataset `format: "csv"` → `pytest.raises(ConfigError, match="format")`.
- `test_bad_share_rejected`: `cap_share: 1.5` → `ConfigError` matching `"cap_share"`.
- `test_missing_required_key`: no `base_model` → `ConfigError` matching `"base_model"`.

`test_cli.py`:
- `test_unimplemented_stage_exits_2(capsys)`: `main(["sft", "--config", "finetune/configs/tiny.yaml"]) == 2` and stderr contains `"stage 'sft' is not implemented yet"`.
- `test_unknown_stage_errors`: `main(["fly", "--config", ...])` raises `SystemExit` with code 2 (argparse).

- [ ] **Step 2: Run, expect failure**

Run: `cd training && python -m pytest tests/finetune -q`
Expected: FAIL / errors with `ModuleNotFoundError: finetune`.

- [ ] **Step 3: Implement** the dataclasses, `load_config` (PyYAML `safe_load`, explicit validation raising `ConfigError`), `__main__.py` with `argparse` subparsers (`data` wired in Task 9; until then all stages print the not-implemented message to stderr and return 2). `tiny.yaml` points `work_dir: ../../.tiny_run` (add `.tiny_run/` to `training/.gitignore`), one dataset `{name: fake, hf_id: fake/fake, split: train, license: mit, format: instruction, fields: {instruction: q, response: a}}`, `mix: {cap_share: 0.5, min_examples: 3, max_repeat: 2, val_fraction: 0.2}`. `requirements.txt`: `pyyaml>=6`, `datasketch>=1.6`, `datasets>=2.19`, `huggingface_hub>=0.23`, `pytest>=8`. `pytest.ini`: `testpaths = tests`, `pythonpath = .`. Workflow: on push and pull_request, `ubuntu-latest`, Python 3.12, `pip install pyyaml datasketch pytest`, `cd training && python -m pytest -q`.

- [ ] **Step 4: Run, expect pass**

Run: `cd training && python -m pytest tests/finetune -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add training/finetune training/tests training/pytest.ini training/.gitignore .github/workflows/finetune-tests.yml
git commit -m "Add finetune package skeleton with config and CLI"
```

---

### Task 2: Example schema and JSONL helpers

**Files:**
- Create: `training/finetune/data/__init__.py`, `training/finetune/data/schema.py`
- Test: `training/tests/finetune/test_schema.py`

**Interfaces:**
- Produces:
  - `@dataclass Example(id: str, source: str, messages: list[dict[str, str]], language: str | None = None)` — `messages` items are `{"role": "system"|"user"|"assistant", "content": str}`.
  - `Example.text() -> str` — all message contents joined with `"\n"`.
  - `Example.answer() -> str` — content of the last `assistant` message (`""` if none).
  - `Example.to_dict() -> dict`, `Example.from_dict(d: dict) -> Example`.
  - `write_jsonl(path: Path, rows: Iterable[dict]) -> int` (creates parent dirs, UTF-8, `ensure_ascii=False`, returns count).
  - `read_jsonl(path: Path) -> Iterator[dict]`.

- [ ] **Step 1: Write failing tests**
- `test_roundtrip(tmp_path)`: an `Example` with Bangla content `"লুপ কীভাবে কাজ করে?"` written and read back equals the original; the file bytes contain the Bangla characters literally (not `\u` escapes).
- `test_answer_is_last_assistant`: messages user/assistant/user/assistant → `answer()` returns the second assistant content.
- `test_text_joins_all`: `text()` contains both the user and assistant content.

- [ ] **Step 2: Run, expect failure** — `python -m pytest tests/finetune/test_schema.py -q` → ImportError.
- [ ] **Step 3: Implement** in `schema.py`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add Example schema and JSONL helpers"`.

---

### Task 3: Sources and license check

**Files:**
- Create: `training/finetune/data/license.py`, `training/finetune/data/sources.py`
- Test: `training/tests/finetune/test_license.py`, `training/tests/finetune/test_sources.py`

**Interfaces:**
- Consumes: `DatasetSpec` (Task 1), `Example` (Task 2).
- Produces:
  - `ALLOWED_LICENSES: frozenset[str]` (values from Global Constraints).
  - `class LicenseError(RuntimeError)`.
  - `normalize_license(s: str) -> str` (strip + lower).
  - `check_licenses(specs: list[DatasetSpec], fetch_license: Callable[[str], str | None]) -> None` — raises `LicenseError` if a spec's license is not allowed, or if `fetch_license(hf_id)` returns a value whose normalized form differs from the spec's (message includes both). `None` from `fetch_license` means "card has no license" → `LicenseError`.
  - `Loader = Callable[[DatasetSpec], Iterable[dict]]`.
  - `row_to_example(spec: DatasetSpec, row: dict, index: int) -> Example | None` — returns `None` for malformed rows.
    - `messages` format: `row[fields.get("messages","messages")]` is a list of `{role, content}`; roles outside system/user/assistant or non-string content → `None`.
    - `instruction` format: `row[fields["instruction"]]` → user, `row[fields["response"]]` → assistant.
    - `commit` format: user = `f"{row[fields.get('message','message')]}\n\n```{lang}\n{old}\n```"`, assistant = `f"```{lang}\n{new}\n```"`, where `old`/`new` come from `fields.get('old','old_contents')`/`fields.get('new','new_contents')` and `lang` from `fields.get('lang','lang')`; `language` set to that `lang`.
    - `id = f"{spec.name}:{index}"`, `source = spec.name`.
  - `iter_examples(spec: DatasetSpec, loader: Loader) -> Iterator[Example | None]` — applies `max_rows` to rows read (malformed rows still count toward `max_rows`).
  - `hf_loader(spec) -> Iterable[dict]` — `datasets.load_dataset(spec.hf_id, split=spec.split, streaming=True, token=os.getenv("HF_TOKEN"))`, imported inside the function.
  - `hf_fetch_license(hf_id: str) -> str | None` — `huggingface_hub.dataset_info(hf_id).card_data.get("license")`; if it is a list, the first element.

- [ ] **Step 1: Write failing tests**

`test_license.py`:
- `test_allowed_variants_pass`: specs with licenses `"MIT"`, `" apache-2.0 "`, `"ODC-By"` and `fetch_license` returning the same strings in lower case → no exception.
- `test_disallowed_license_stops`: `"cc-by-nc-4.0"` → `LicenseError` matching `"cc-by-nc-4.0"`.
- `test_card_mismatch_stops`: spec `mit`, card `"gpl-3.0"` → `LicenseError` whose message contains both `"mit"` and `"gpl-3.0"`.
- `test_card_without_license_stops`: `fetch_license` returns `None` → `LicenseError`.

`test_sources.py`:
- `test_instruction_row`: `{"q": "Reverse a string in Go", "a": "```go\n...\n```"}` → user/assistant messages in order.
- `test_messages_row` and `test_messages_bad_role_skipped` (role `"tool"` → `None`).
- `test_commit_row_sets_language`: `lang: "Rust"` → `ex.language == "Rust"` and the assistant content starts with ` ```Rust`.
- `test_malformed_rows_return_none`: missing `"a"`; `"a": None`; `"a": 42` → all `None`.
- `test_max_rows_applied`: loader yields 10 rows, `max_rows=4` → `iter_examples` yields 4 items.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** `license.py` and `sources.py`.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add dataset sources and license checks"`.

---

### Task 4: Secret detection

**Files:**
- Create: `training/finetune/data/secrets.py`
- Test: `training/tests/finetune/test_secrets.py`

**Interfaces:**
- Produces: `find_secrets(text: str) -> list[str]` — returns the kinds found (empty list = clean). Kinds and patterns:
  - `aws_key`: `\bAKIA[0-9A-Z]{16}\b`
  - `github_token`: `\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b` or `\bgithub_pat_[A-Za-z0-9_]{60,}\b`
  - `openai_key`: `\bsk-[A-Za-z0-9_-]{32,}\b`
  - `slack_token`: `\bxox[abprs]-[A-Za-z0-9-]{10,}\b`
  - `private_key`: `-----BEGIN (RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----`
  - `assigned_secret`: `(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*["']([^"'\s]{12,})["']` — but **not** when the captured value is a placeholder: contains `<`, `>`, `{`, `}`, `$`, starts with `your`/`YOUR`, or is a single repeated character (`xxxxxxxxxxxx`, `************`).
  - `email`: `\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b` — **except** domains `example.com`, `example.org`, `example.net`, `test.com`, `localhost`, and addresses whose local part is `user`, `you`, `name`, `test`, `noreply`.

- [ ] **Step 1: Write failing tests** — parametrized:
  - dropped: `"key = 'AKIA" + "A"*16 + "'"` → `["aws_key"]`; `"ghp_" + "a"*36` → contains `"github_token"`; `"-----BEGIN RSA PRIVATE KEY-----"` → contains `"private_key"`; `'password = "hunter2hunter2"'` → contains `"assigned_secret"`; `"mail me at rahim.k@gmail.com"` → contains `"email"`.
  - kept (empty list): `'password = os.getenv("DB_PASS")'`, `'api_key = "<YOUR_KEY>"'`, `'token = "xxxxxxxxxxxxxxxx"'`, `'api_key = "your-api-key-here"'`, `"contact: user@example.com"`, `"def sk(x): return x"`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** with precompiled regexes.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add secret detection for training data"`.

---

### Task 5: Quality checks

**Files:**
- Create: `training/finetune/data/quality.py`
- Test: `training/tests/finetune/test_quality.py`

**Interfaces:**
- Consumes: `Example`, `CleanConfig`.
- Produces:
  - `extract_code_blocks(text: str) -> list[tuple[str, str]]` — ` ```lang\n…\n``` ` fences → `(lang_tag_lowercased_or_"", code)`.
  - `quality_problem(ex: Example, cfg: CleanConfig) -> str | None` — `None` if fine, else one of: `"too_short"` (`len(ex.answer()) < cfg.min_chars`), `"too_long"` (`len(ex.text()) > cfg.max_chars`), `"bad_encoding"` (contains `"\ufffd"` or a C0 control character other than `\t\n\r`), `"empty_answer"`, `"python_syntax"` (a block tagged `python`/`py` that `ast.parse` rejects).

- [ ] **Step 1: Write failing tests**
  - `test_bangla_is_fine`: answer `"এই ফাংশনটা একটা তালিকা উল্টে দেয়।\n```python\ndef rev(xs):\n    return xs[::-1]\n```"` → `None`.
  - `test_replacement_char_rejected` → `"bad_encoding"`.
  - `test_broken_python_rejected`: ` ```python\ndef f(:\n``` ` → `"python_syntax"`.
  - `test_other_languages_not_parsed`: ` ```rust\nfn main( {\n``` ` → `None` (only Python is parsed).
  - `test_length_limits`: answer of 5 chars → `"too_short"`; text of 30001 chars with `max_chars=20000` → `"too_long"`.
  - `test_extract_blocks`: two fences, tags `Python` and none → `[("python", …), ("", …)]`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add quality checks for training examples"`.

---

### Task 6: Exact and near-duplicate removal

**Files:**
- Create: `training/finetune/data/dedup.py`
- Test: `training/tests/finetune/test_dedup.py`

**Interfaces:**
- Produces:
  - `tokens(text: str) -> list[str]` — `re.findall(r"\w+", text.lower())` (Python's `\w` is Unicode-aware, so Bangla works). Shared with Task 7.
  - `exact_key(text: str) -> str` — sha256 of whitespace-collapsed, lower-cased text.
  - `class Deduper(threshold: float, num_perm: int)` with `seen(text: str) -> bool` — `True` if an exact or MinHash-near duplicate was already added; otherwise records it and returns `False`. MinHash over word 5-shingles of `tokens(text)` (texts with fewer than 5 tokens use the tokens themselves), `datasketch.MinHashLSH(threshold, num_perm)`.

- [ ] **Step 1: Write failing tests**
  - `test_exact_duplicate_whitespace`: `"def f():\n  return 1"` then `"def  f():\n\treturn 1"` → second `seen` is `True`.
  - `test_near_duplicate_detected`: a 60-word answer, then the same with one word changed → `True`.
  - `test_different_texts_kept`: two unrelated 60-word texts → both `False`.
  - `test_bangla_near_duplicate`: a 40-word Bangla paragraph and the same with one word changed → `True`.
  - `test_short_text_does_not_crash`: `"hi"` then `"hello"` → both `False`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add exact and MinHash deduplication"`.

---

### Task 7: Eval contamination filter

**Files:**
- Create: `training/finetune/data/contamination.py`
- Test: `training/tests/finetune/test_contamination.py`

**Interfaces:**
- Consumes: `tokens` (Task 6).
- Produces: `class ContaminationIndex(eval_texts: Iterable[str], n: int)` with `is_contaminated(text: str) -> bool` — `True` if any n-gram of `tokens(text)` appears among the n-grams of any eval text. Eval texts shorter than `n` tokens are indexed as one whole-text gram and match only if that exact token sequence appears in `text`.

- [ ] **Step 1: Write failing tests**
  - `test_copied_problem_detected`: eval text = a 30-word HumanEval-style docstring; training text embeds it with extra words around → `True`.
  - `test_unrelated_text_clean` → `False`.
  - `test_case_and_spacing_ignored`: the eval text upper-cased with doubled spaces inside training text → `True`.
  - `test_short_eval_text`: eval `"add two numbers"`, `n=13`; text `"please add two numbers now"` → `True`; text `"add numbers"` → `False`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** with a `set` of n-gram tuples.
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add eval contamination filter"`.

---

### Task 8: Language detection and per-language mix

**Files:**
- Create: `training/finetune/data/languages.py`, `training/finetune/data/language.py`, `training/finetune/data/mix.py`
- Test: `training/tests/finetune/test_language.py`, `training/tests/finetune/test_mix.py`

**Interfaces:**
- Consumes: `Example`, `MixConfig`, `extract_code_blocks` (Task 5).
- Produces:
  - `ALIASES: dict[str, str]` in `languages.py` — lower-case alias → canonical name, covering at least: python/py, javascript/js/node, typescript/ts, java, c, c++/cpp/cc/cxx, c#/csharp/cs, go/golang, rust/rs, php, ruby/rb, kotlin/kt, swift, scala, shell/bash/sh/zsh, lua, r, perl/pl, julia/jl, dart, sql, html, css, haskell/hs, elixir/ex, erlang, clojure/clj, f#/fsharp, ocaml/ml, fortran/f90, cobol, matlab, objective-c/objc, powershell/ps1, groovy, vb/vbnet, zig, nim, crystal, d, assembly/asm/nasm, verilog, vhdl, solidity/sol, yaml/yml, json, dockerfile, makefile/make, cmake, lisp/commonlisp, scheme, racket, prolog, tcl, awk, coffeescript/coffee, elm, purescript, idris, agda, ada, pascal/delphi, vue, svelte, graphql, protobuf/proto, latex/tex, markdown/md, toml, xml.
  - `canonical(name: str | None) -> str | None`.
  - `detect_language(ex: Example) -> str` — order: `canonical(ex.language)`; else the canonical form of the most common tag among the answer's code blocks; else `"unknown"`.
  - `mix(by_lang: dict[str, list[Example]], cfg: MixConfig) -> tuple[list[Example], dict[str, dict[str, int]]]` — returns the shuffled mixed list and stats `{lang: {"available": a, "used": u, "repeats": r}}`.

    Algorithm (deterministic with `random.Random(cfg.seed)`):
    1. `total = sum(len(v))`; `cap = max(cfg.min_examples, int(cfg.cap_share * total))`.
    2. For each language: shuffle a copy; if `len > cap`, keep the first `cap`.
    3. If `len < cfg.min_examples`, repeat the list whole until reaching `min_examples` or `cfg.max_repeat` total copies, whichever comes first (the last partial copy is truncated to land exactly on `min_examples`). Repeated copies get ids suffixed `#r2`, `#r3`.
    4. Concatenate all languages and shuffle.

- [ ] **Step 1: Write failing tests**

`test_language.py`:
- `test_explicit_language_wins`: `language="golang"` and a `python` block → `"go"`.
- `test_from_fence`: two ` ```cpp ` blocks and one ` ```python ` → `"c++"`.
- `test_unknown`: no fence tag, no language → `"unknown"`.

`test_mix.py`:
- `test_big_language_capped`: python 100, go 10, `cap_share=0.25`, `min_examples=5` → python used `max(5, int(0.25*110)) = 27`, go used `10`.
- `test_small_language_repeated`: rust 3, `min_examples=8`, `max_repeat=2` → rust used `6`, repeats `2`; with `max_repeat=3` → used `8`, repeats `3`.
- `test_deterministic`: same input and seed twice → identical id order.
- `test_repeat_ids_unique`: all ids in the output are distinct.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect pass.**
- [ ] **Step 5: Commit** — `git commit -m "Add language detection and per-language data mix"`.

---

### Task 9: Data pipeline, report and CLI wiring

**Files:**
- Create: `training/finetune/data/pipeline.py`, `training/finetune/configs/spark.yaml`, `training/finetune/README.md`
- Modify: `training/finetune/__main__.py` (wire `data`), `training/README.md` (roadmap step ৪ → link to `finetune/README.md`)
- Test: `training/tests/finetune/test_pipeline.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `class EmptyStageError(RuntimeError)` — message `"no examples left after <stage>"`.
  - `@dataclass DataReport(counts: dict[str, int], languages: dict[str, dict[str, int]], train: int, val: int)` — `counts` keys: `loaded`, `skipped_malformed`, `secrets`, `quality`, `duplicates`, `contaminated`, `kept`.
  - `run_data(cfg: Config, loader: Loader = hf_loader, fetch_license: Callable[[str], str | None] = hf_fetch_license) -> DataReport`:
    1. `check_licenses(cfg.datasets + cfg.eval_sets, fetch_license)` before loading anything.
    2. Build `ContaminationIndex` from the `text()` of every example of every `eval_sets` entry.
    3. Stream each dataset through: malformed → secrets (`find_secrets(ex.text())`) → `quality_problem` → `Deduper.seen(ex.text())` → contamination; raise `EmptyStageError` with the stage name if a stage leaves zero examples overall.
    4. Set `ex.language = detect_language(ex)`, group, `mix`.
    5. Prepend `{"role": "system", "content": cfg.system_prompt}` to every example that has no system message.
    6. Split: the last `max(1, round(val_fraction * n))` examples (after the mix's shuffle) → `val`, but repeated copies (`#r` ids) never go to `val`; write `work_dir/data/sft.jsonl`, `work_dir/data/val.jsonl`, `work_dir/data/report.json` (the `DataReport` as JSON) and `work_dir/data/report.md` (a counts table and a per-language table sorted by `used` descending, columns `language | available | used | repeats`).
  - CLI: `python -m finetune data --config X` → runs `run_data(load_config(X))`, prints the counts, returns 0; `LicenseError`, `EmptyStageError`, `ConfigError` → message to stderr, return 1.
  - `spark.yaml`: `name: spark`, `base_model: Qwen/Qwen2.5-Coder-1.5B-Instruct`, `work_dir: ../../runs/spark` (add `runs/` to `training/.gitignore`), `system_prompt:` a short Ilma Code identity line consistent with `server/main.py`'s `_IDENTITY`/`_CODE_PROMPT`, datasets `OpenCoder-LLM/opc-sft-stage2` (mit, `messages` or `instruction` per its card), `ise-uiuc/Magicoder-OSS-Instruct-75K` (mit, instruction: `problem`/`solution`), `bigcode/commitpackft` (mit, commit), `bigcode/self-oss-instruct-sc2-exec-filter-50k` (odc-by, instruction: `instruction`/`response`); `eval_sets`: `openai/openai_humaneval` (mit, instruction: `prompt`/`canonical_solution`) and `google-research-datasets/mbpp` (cc-by-4.0, instruction: `text`/`code`). Each entry gets a `# verify on huggingface.co: license, split, field names` comment — they are checked automatically by `check_licenses` on the first real run, and field names are checked by the malformed counter being near zero.
  - `finetune/README.md`: Bangla, how to install, run `python -m finetune data --config finetune/configs/spark.yaml` on the GPU machine with `HF_TOKEN`, what each output file is, how to read `report.md`.

- [ ] **Step 1: Write failing tests** (fake `loader` returning rows by `spec.name`, fake `fetch_license` returning the spec license):
  - `test_end_to_end_tiny(tmp_path)`: config based on `tiny.yaml` with `work_dir=tmp_path`; rows include a clean Go answer ×2 (exact dup), a Python answer with an AWS key, a broken-Python answer, a HumanEval-copy (also in the fake eval set), a Bangla Rust explanation, a malformed row, and 6 more clean distinct rows → `report.counts == {"loaded": 13, "skipped_malformed": 1, "secrets": 1, "quality": 1, "duplicates": 1, "contaminated": 1, "kept": 8}`; `sft.jsonl` + `val.jsonl` exist; every line's first message has role `system`; `report.md` contains `"| rust |"`.
  - `test_license_failure_loads_nothing`: `fetch_license` returns `"gpl-3.0"` → `LicenseError`, and the fake loader records zero calls.
  - `test_all_filtered_raises`: every row has a secret → `EmptyStageError` matching `"secrets"`.
  - `test_val_has_no_repeats`: with `min_examples` forcing repeats → no id in `val.jsonl` contains `"#r"`.
  - `test_cli_data_tiny(tmp_path, monkeypatch)`: monkeypatch `finetune.data.pipeline.hf_loader` and `hf_fetch_license` with fakes, run `main(["data", "--config", str(cfg_path)])` → returns 0 and `sft.jsonl` exists.
  - `test_spark_config_loads`: `load_config("finetune/configs/spark.yaml")` succeeds, all licenses are in `ALLOWED_LICENSES`.

- [ ] **Step 2: Run, expect failure.**
- [ ] **Step 3: Implement** `pipeline.py`, wire the CLI, write `spark.yaml` and the READMEs.
- [ ] **Step 4: Run the whole suite, expect pass**

Run: `cd training && python -m pytest -q`
Expected: all tests pass, no network access attempted.

- [ ] **Step 5: Manual smoke run**

Run: `cd training && python -m finetune sft --config finetune/configs/spark.yaml; echo $?`
Expected: `stage 'sft' is not implemented yet`, exit code `2`.

- [ ] **Step 6: Commit**

```bash
git add training
git commit -m "Add the data stage: clean, dedupe, decontaminate and balance training data"
```
