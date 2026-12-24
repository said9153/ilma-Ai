# Ilma Fine-tune: Bangla Data and SFT Stage — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `bangla` stage (Bangla explanations for part of the SFT data, code kept byte-for-byte) and the `sft` stage (LoRA instruction training with loss on the answer only, validation loss, resumable checkpoints), both runnable end-to-end on CPU with a tiny random model.

**Architecture:** Two new subpackages under `training/finetune/`. `bangla/` picks a share of `sft.jsonl`, asks an injected `generate(prompts) -> list[str]` function (real: vLLM on the GPU machine; tests: a fake) to rewrite only the prose in Bangla, and keeps an answer only if its code blocks are identical and its prose is mostly Bangla script. `sft/` turns each example into TRL's conversational prompt/completion form (so TRL masks the prompt), builds an `SFTTrainer` with a PEFT LoRA config, and saves the adapter. The base model name `tiny-random` builds a 2-layer Qwen2 model and a byte-level tokenizer with a Qwen-style chat template in memory, so every test runs offline.

**Tech Stack:** Python 3.10+, PyTorch, transformers ≥ 5, TRL ≥ 1.20 (`SFTConfig`, `SFTTrainer`), PEFT ≥ 0.22 (`LoraConfig`), `tokenizers` (tiny tokenizer), bitsandbytes (QLoRA, GPU only), vLLM (Bangla generation, GPU only), pytest. Verified on this machine: torch 2.16, transformers 5.27.1, TRL 1.20.0, PEFT 0.22.0 — a prompt/completion row trains only on the completion tokens (13 of 48 tokens in the prototype) and a 3-step tiny run takes under 1 s.

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md` (sections 5.1, 5.2 "বাংলা ডেটা", 5.3, 5.8; work order step 3). Previous plan: `docs/superpowers/plans/2026-12-21-ilma-finetune-data-pipeline.md`.

**Scope:** spec step 3 plus the Bangla-data piece the data plan deferred here. Not in scope: `sample`/`execute`/`dpo` (plans 3–4), the Bangla eval set and the gate (plan 5), merge/GGUF/`run_all.sh`/Dockerfile (plan 6). No GPU is rented by this plan.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run from `training/`.
- One CLI: `python -m finetune <stage> --config <yaml>`. After this plan `data`, `bangla` and `sft` work; `sample`, `execute`, `dpo`, `eval`, `export` still exit 2 with `stage '<name>' is not implemented yet`.
- Every setting lives in YAML; Spark (bf16 LoRA) → Flow (QLoRA 4-bit) is a config change only (`sft.quantize_4bit: true`).
- Stage files: `bangla` reads `work_dir/data/sft.jsonl`, writes `work_dir/bangla/{bangla.jsonl, review.md, report.json}`. `sft` reads `work_dir/data/{sft.jsonl, val.jsonl}` and, if present, `work_dir/bangla/bangla.jsonl`; writes `work_dir/sft/{adapter/, checkpoints/, report.json}`.
- Loss only on the final assistant message. System prompt in training = `cfg.system_prompt` (already set by the data stage).
- Heavy libraries (`torch`, `transformers`, `trl`, `peft`, `vllm`, `bitsandbytes`) are imported only inside functions that need them, so `python -m finetune data` and the data tests keep working without them.
- No network in tests: tests set `HF_HUB_OFFLINE=1`; the only model used is `tiny-random`.
- No secrets in files: `HF_TOKEN` only from the environment.
- Code comments and docs: Bangla prose, English identifiers.

## Review Focus

1. **`sft` run before `data`** (no `sft.jsonl`) → exit 1 with `run the data stage first: <path> not found`, no traceback.
2. **Rows the trainer cannot use** (last message not from the assistant, empty answer, no user message) → skipped and counted in `report.json` as `skipped`, the run continues; if nothing is left → exit 1.
3. **`--resume` with no checkpoint yet** → starts fresh and logs `no checkpoint found, starting fresh`, instead of TRL's "no valid checkpoint" crash.
4. **`quantize_4bit: true` on a machine without CUDA** → exit 1 with `quantize_4bit needs a CUDA GPU`, before any model is loaded. Likewise `bf16` silently falls back to fp32 on CPU instead of crashing.
5. **Bangla rewrite that changes code or stays English** (model "fixes" a variable, drops a fence, or answers in English) → that example is rejected and counted (`code_changed`, `not_bangla`), never written to `bangla.jsonl`.

---

## File Structure

| File | Responsibility |
|---|---|
| `training/finetune/config.py` | + `TrainConfig`, `BanglaConfig`; `Config.sft`, `Config.bangla` |
| `training/finetune/tiny_model.py` | `build_tiny(seed)` → tiny Qwen2 model + tokenizer, in memory |
| `training/finetune/bangla/__init__.py` | empty |
| `training/finetune/bangla/check.py` | `bangla_ratio`, `same_code`, `split_prose` |
| `training/finetune/bangla/stage.py` | `run_bangla(cfg, generate)`, prompt, selection, `vllm_generate` |
| `training/finetune/sft/__init__.py` | empty |
| `training/finetune/sft/convert.py` | `to_prompt_completion`, `load_rows` |
| `training/finetune/sft/train.py` | `load_base`, `build_trainer`, `run_sft` |
| `training/finetune/__main__.py` | wire `bangla` and `sft` (+ `--resume`) |
| `training/finetune/configs/{tiny,spark}.yaml` | `sft:` and `bangla:` sections |
| `training/finetune/requirements-train.txt` | GPU/training deps |
| `training/finetune/README.md` | how to run `bangla` and `sft` |
| `.github/workflows/finetune-tests.yml` | + job with CPU torch running all tests |
| `training/tests/finetune/test_{config,tiny_model,bangla_check,bangla_stage,sft_convert,sft_train,cli}.py` | tests |

---

### Task 1: Config sections for SFT and Bangla

**Files:**
- Modify: `training/finetune/config.py`, `training/finetune/configs/tiny.yaml`, `training/finetune/configs/spark.yaml`
- Test: `training/tests/finetune/test_config.py`

**Interfaces:**
- Produces:
  - `TrainConfig` (frozen dataclass), defaults: `lora_r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", learning_rate=2e-4, epochs=2.0, batch_size=4, grad_accum=8, max_length=4096, warmup_ratio=0.03, logging_steps=10, eval_steps=500, save_steps=500, save_total_limit=3, bf16=True, quantize_4bit=False, max_steps=-1, seed=1234`
  - `BanglaConfig` (frozen dataclass), defaults: `share=0.05, model="Qwen/Qwen2.5-Coder-32B-Instruct", min_bangla_ratio=0.5, max_tokens=2048, review_samples=30, seed=1234`
  - `Config.sft: TrainConfig`, `Config.bangla: BanglaConfig` (both optional in YAML → defaults)

- [ ] **Step 1: Write the failing tests** in `test_config.py`:
  - `test_sft_and_bangla_default_when_missing`: a config with no `sft`/`bangla` keys → `cfg.sft == TrainConfig()` and `cfg.bangla == BanglaConfig()`.
  - `test_sft_values_read_from_yaml`: `sft: {lora_r: 8, quantize_4bit: true, max_steps: 3}` → those three values set, others default.
  - `test_sft_unknown_key_rejected`: `sft: {lr: 1}` → `ConfigError` whose message contains `sft: unknown keys ['lr']`.
  - `test_sft_invalid_values_rejected` (parametrized): `lora_r: 0`, `learning_rate: 0`, `epochs: 0`, `batch_size: 0`, `max_length: 16` → `ConfigError` naming the key (`max_length` must be ≥ 64).
  - `test_bangla_share_range`: `bangla: {share: 1.5}` and `{min_bangla_ratio: -0.1}` → `ConfigError`; `share: 0` is allowed (stage then writes nothing).
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_config.py -q` — Expected: the 5 new tests FAIL (`TrainConfig` not defined).
- [ ] **Step 3: Implement** both dataclasses with `_sub` (reuse) and the checks above inside `load_config`.
- [ ] **Step 4: Add `sft:` and `bangla:` to the YAMLs.** `tiny.yaml`: `sft: {lora_r: 4, lora_alpha: 8, batch_size: 2, grad_accum: 1, max_length: 256, max_steps: 3, eval_steps: 2, save_steps: 2, logging_steps: 1, bf16: false}`, `bangla: {share: 0.5, review_samples: 2}`. `spark.yaml`: `sft:` with the defaults written out and a Bangla comment per hyperparameter; `bangla:` with the defaults and a comment on cost (share 0.05 of ~1M rows ≈ 50k rewrites by the 32B model, several GPU hours; raise it only after reading the first `review.md`).
- [ ] **Step 5: Run** `python -m pytest tests/finetune -q` — Expected: all pass.
- [ ] **Step 6: Commit** `git commit -m "Add SFT and Bangla settings to the fine-tune config"`

### Task 2: Tiny model for offline runs

**Files:**
- Create: `training/finetune/tiny_model.py`, `training/finetune/requirements-train.txt`
- Test: `training/tests/finetune/test_tiny_model.py`

**Interfaces:**
- Produces: `TINY = "tiny-random"`; `build_tiny(seed: int = 0) -> tuple[PreTrainedModel, PreTrainedTokenizerFast]`.
  - Tokenizer: byte-level BPE trained in memory on a few code + Bangla lines, vocab ≈ 400, special tokens `<|endoftext|>` (pad), `<|im_start|>`, `<|im_end|>` (eos), chat template `{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}` (Qwen's layout without its tool logic).
  - Model: `Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512, pad_token_id, eos_token_id))`, seeded with `torch.manual_seed(seed)`.

- [ ] **Step 1: Write the failing tests** (module starts with `pytest.importorskip("trl")`):
  - `test_template_matches_qwen_layout`: `tok.apply_chat_template([{"role":"user","content":"hi"}], tokenize=False, add_generation_prompt=True) == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"`.
  - `test_bangla_round_trips`: `tok.decode(tok.encode("আমি কোড লিখি")) == "আমি কোড লিখি"`.
  - `test_same_seed_same_weights`: two `build_tiny(1)` models have equal `state_dict` tensors.
  - `test_forward_pass_shapes`: logits shape is `(1, n, len(tok))` for an encoded sentence.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_tiny_model.py -q` — Expected: FAIL (`No module named 'finetune.tiny_model'`).
- [ ] **Step 3: Implement** `build_tiny`; write `requirements-train.txt`: `-r requirements.txt`, `torch>=2.4`, `transformers>=5.0`, `trl>=1.20`, `peft>=0.22`, `accelerate>=1.0`, `tokenizers>=0.20`, and GPU-only lines with an environment marker comment: `bitsandbytes>=0.45; platform_system == "Linux"`, `vllm>=0.8; platform_system == "Linux"`.
- [ ] **Step 4: Run** the test file — Expected: 4 passed.
- [ ] **Step 5: Commit** `git commit -m "Add an in-memory tiny Qwen2 model for offline fine-tune tests"`

### Task 3: Bangla checks

**Files:**
- Create: `training/finetune/bangla/__init__.py`, `training/finetune/bangla/check.py`
- Test: `training/tests/finetune/test_bangla_check.py`

**Interfaces:**
- Consumes: `finetune.data.quality.extract_code_blocks(text) -> list[tuple[str, str]]`
- Produces:
  - `split_prose(text: str) -> str` — the text with every fenced code block and inline `` `code` `` span removed.
  - `bangla_ratio(text: str) -> float` — letters in U+0980–U+09FF ÷ all letters (Unicode category L*) in `split_prose(text)`; `0.0` when there are no letters.
  - `same_code(original: str, rewritten: str) -> bool` — the list of code strings from `extract_code_blocks` is identical (same count, same order, byte-equal after `rstrip("\n")`); language tags may differ only in case.

- [ ] **Step 1: Write the failing tests:**
  - `test_ratio_pure_bangla` → `bangla_ratio("এই ফাংশন দুটো সংখ্যা যোগ করে।") == 1.0`
  - `test_ratio_ignores_code`: Bangla sentence + a ```` ```python ```` block full of English → ratio `1.0`.
  - `test_ratio_mixed`: `"এই function টা add করে"` → between 0.4 and 0.8 (Banglish code words are normal).
  - `test_ratio_english_only` → `0.0`; `test_ratio_no_letters` (`"```\nx=1\n```"`) → `0.0`.
  - `test_same_code_identical_blocks` → True when only prose differs.
  - `test_same_code_detects_changed_line`, `test_same_code_detects_dropped_block`, `test_same_code_detects_reordered_blocks` → False.
  - `test_same_code_ignores_tag_case_and_trailing_newline`: ```` ```Python ```` vs ```` ```python ````, code with/without final `\n` → True.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_bangla_check.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** the three functions (pure Python, no heavy imports).
- [ ] **Step 4: Run** — Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add checks that a Bangla rewrite keeps code and is Bangla"`

### Task 4: `bangla` stage

**Files:**
- Create: `training/finetune/bangla/stage.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_bangla_stage.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `Config.bangla`, `Example`, `read_jsonl`, `write_jsonl`, `bangla_ratio`, `same_code`, `EmptyStageError` (from `finetune.data.pipeline`).
- Produces:
  - `Generate = Callable[[list[str]], list[str]]`
  - `REWRITE_PROMPT: str` — instruction (English, so the 32B model follows it reliably): rewrite the explanation in natural Bengali as a Bangladeshi senior engineer would write it; keep every fenced code block and inline code exactly as is; keep technical terms in English where Bengali programmers usually do; output only the rewritten answer. The original answer is appended after a line `ANSWER:`.
  - `BanglaReport(selected: int, kept: int, code_changed: int, not_bangla: int, empty: int)`
  - `run_bangla(cfg: Config, generate: Generate) -> BanglaReport`
  - `vllm_generate(cfg: Config) -> Generate` — lazily imports `vllm`, builds `LLM(cfg.bangla.model)`, applies the chat template, `SamplingParams(temperature=0.3, max_tokens=cfg.bangla.max_tokens)`. GPU-only; not unit-tested (no GPU here).
- Selection: from `sft.jsonl`, only original rows (id without `#r`) whose answer has prose (`split_prose(answer).strip()`) and `bangla_ratio(answer) < 0.2`; pick `round(share * len(candidates))` with `random.Random(seed)`. Output rows: same messages with the answer replaced, `id = <old id> + "#bn"`, `source = <old source> + "+bangla"`, same language.
- `review.md`: `review_samples` random kept rows, each as "### <id>", original answer, rewritten answer — for the user to read (spec 5.2).

- [ ] **Step 1: Write the failing tests** with a fake `generate` and rows written to `tmp_path/work/data/sft.jsonl`:
  - `test_keeps_good_rewrite`: fake returns Bangla prose + the same code → `kept == 1`, row in `bangla.jsonl` with `#bn` id and Bangla answer.
  - `test_rejects_changed_code` → `code_changed == 1`, nothing written for it.
  - `test_rejects_english_rewrite` → `not_bangla == 1`.
  - `test_rejects_empty_output` → `empty == 1`.
  - `test_skips_rows_already_bangla_and_repeats`: a Bangla answer and a `#r2` row are never sent to `generate` (assert on the prompts the fake received).
  - `test_share_zero_writes_empty_file`: `share: 0` → `bangla.jsonl` exists and is empty, `generate` never called.
  - `test_prompt_contains_answer_and_rule`: the prompt sent contains the original answer after `ANSWER:` and the words `exactly as is`.
  - `test_missing_sft_jsonl_raises`: → `EmptyStageError` with `run the data stage first`.
  - `test_review_md_written`: contains `### ` headings, ≤ `review_samples` entries.
  - In `test_cli.py`: `test_bangla_stage_without_gpu_exits_1`: monkeypatch `finetune.bangla.stage.vllm_generate` to raise `ImportError("vllm")` → `main(["bangla", ...]) == 1` and stderr contains `vllm is not installed`.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_bangla_stage.py tests/finetune/test_cli.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** `stage.py`; in `__main__.py` add `"bangla"` to `STAGES` right after `"data"` and dispatch it: `run_bangla(cfg, vllm_generate(cfg))`, catching `ImportError` → `error: vllm is not installed (GPU machine only): pip install -r finetune/requirements-train.txt`, exit 1; print the report counts and the `review.md` path.
- [ ] **Step 4: Run** `python -m pytest tests/finetune -q` — Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add the bangla stage: Bangla explanations with code kept unchanged"`

### Task 5: Rows → TRL prompt/completion

**Files:**
- Create: `training/finetune/sft/__init__.py`, `training/finetune/sft/convert.py`
- Test: `training/tests/finetune/test_sft_convert.py`

**Interfaces:**
- Consumes: `read_jsonl`, `Example.from_dict`
- Produces:
  - `to_prompt_completion(ex: Example) -> dict | None` → `{"prompt": messages[:-1], "completion": [messages[-1]]}`; `None` when the last message is not `assistant`, its content is empty/whitespace, or there is no `user` message before it.
  - `load_rows(paths: list[Path]) -> tuple[list[dict], int]` — rows from every existing path in order, plus the count of skipped rows. A missing path is ignored (callers check required files themselves).

- [ ] **Step 1: Write the failing tests:**
  - `test_single_turn`: system+user+assistant → prompt = [system, user], completion = [assistant].
  - `test_multi_turn_trains_last_answer_only`: 5 messages → prompt has 4, completion has the last.
  - `test_rejects_last_not_assistant`, `test_rejects_empty_answer`, `test_rejects_no_user` → `None`.
  - `test_load_rows_counts_skipped`: a file with 2 good + 1 bad row → `(2 rows, 1)`.
  - `test_load_rows_merges_files_in_order_and_ignores_missing`.
  - `test_bangla_text_unchanged`: Bangla content passes through byte-identical.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_sft_convert.py -q` — Expected: FAIL.
- [ ] **Step 3: Implement** (pure Python).
- [ ] **Step 4: Run** — Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Convert SFT examples to prompt/completion rows"`

### Task 6: `sft` stage

**Files:**
- Create: `training/finetune/sft/train.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_sft_train.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `Config.sft`, `Config.base_model`, `TINY`/`build_tiny`, `load_rows`, `EmptyStageError`, `ConfigError`.
- Produces:
  - `load_base(cfg: Config) -> tuple[model, tokenizer]` — `tiny-random` → `build_tiny(cfg.sft.seed)`; otherwise `AutoTokenizer.from_pretrained` + `AutoModelForCausalLM.from_pretrained(dtype=torch.bfloat16 if bf16 on CUDA else float32)`; with `quantize_4bit` → `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)` + `peft.prepare_model_for_kbit_training`. Token from `HF_TOKEN` env only.
  - `build_trainer(cfg: Config, train_rows: list[dict], val_rows: list[dict]) -> SFTTrainer` — `trl.SFTConfig(output_dir=work_dir/"sft"/"checkpoints", num_train_epochs, max_steps, per_device_train_batch_size, gradient_accumulation_steps, learning_rate, warmup_ratio, lr_scheduler_type="cosine", logging_steps, max_length, packing=False, completion_only_loss=True, bf16=<cfg.sft.bf16 and cuda>, use_cpu=<not cuda>, eval_strategy="steps" if val_rows else "no", eval_steps, save_strategy="steps", save_steps, save_total_limit, report_to="none", seed, gradient_checkpointing=<cuda>)`; `peft_config=LoraConfig(r, lora_alpha, lora_dropout, target_modules, task_type="CAUSAL_LM")`.
  - `SftReport(train_rows: int, val_rows: int, skipped: int, train_loss: float, eval_loss: float | None, adapter: str)`
  - `run_sft(cfg: Config, resume: bool = False) -> SftReport` — checks inputs, raises `ConfigError("quantize_4bit needs a CUDA GPU")` before loading when `quantize_4bit` and no CUDA; train rows = `data/sft.jsonl` + `bangla/bangla.jsonl`; val rows = `data/val.jsonl`; `EmptyStageError` when 0 train rows; resume → `get_last_checkpoint(checkpoints)` or log `no checkpoint found, starting fresh`; saves adapter + tokenizer to `work_dir/sft/adapter`; writes `work_dir/sft/report.json`.

- [ ] **Step 1: Write the failing tests** (`pytest.importorskip("trl")`; an autouse fixture sets `HF_HUB_OFFLINE=1`; a helper writes a tiny config with `work_dir=tmp_path` and 8 Bangla+English rows to `data/sft.jsonl`, 2 to `val.jsonl`):
  - `test_loss_only_on_answer`: from `build_trainer(...)`, the first row's non-`-100` labels decode to `<answer><|im_end|>\n` exactly.
  - `test_run_sft_writes_adapter_and_report`: `adapter/adapter_config.json`, `adapter/adapter_model.safetensors` exist; `report.json` has `train_rows == 8`, `val_rows == 2`, finite `train_loss`, non-null `eval_loss`.
  - `test_bangla_rows_are_added`: with 3 rows in `bangla/bangla.jsonl` → `train_rows == 11`.
  - `test_no_val_rows_trains_without_eval`: empty `val.jsonl` → runs, `eval_loss is None`.
  - `test_missing_data_raises`: no `data/sft.jsonl` → `EmptyStageError` with `run the data stage first`.
  - `test_all_rows_unusable_raises`: only bad rows → `EmptyStageError`, and `skipped` reported in the message.
  - `test_resume_without_checkpoint_starts_fresh` (caplog has `no checkpoint found`), `test_resume_continues_from_checkpoint`: run with `max_steps: 2`, then `max_steps: 3` with `resume=True` → `trainer_state.json` of the final checkpoint has `global_step == 3`.
  - `test_4bit_without_cuda_fails_early`: `quantize_4bit: true` → `ConfigError` `quantize_4bit needs a CUDA GPU` (monkeypatch `torch.cuda.is_available` → False; assert `load_base` never called).
  - In `test_cli.py`: replace `test_unimplemented_stage_exits_2` to use `sample`; add `test_sft_stage_runs_on_tiny` (`main(["sft", "--config", <tmp cfg>]) == 0`, stdout contains `adapter:`) and `test_sft_before_data_exits_1` (stderr `run the data stage first`).
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_sft_train.py tests/finetune/test_cli.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** `train.py`; in `__main__.py` add `--resume` (store_true) and dispatch `sft` → `run_sft(cfg, resume=args.resume)`, catching `ConfigError`, `EmptyStageError`, and `ImportError` (→ `error: training libraries missing: pip install -r finetune/requirements-train.txt`), exit 1; print the report fields and `adapter: <path>`.
- [ ] **Step 4: Run** `python -m pytest tests/finetune -q` — Expected: all pass, and the whole suite runs in under 2 minutes on CPU.
- [ ] **Step 5: Commit** `git commit -m "Add the sft stage: LoRA training with loss on answers only"`

### Task 7: CI, docs, and the tiny end-to-end check

**Files:**
- Modify: `.github/workflows/finetune-tests.yml`, `training/finetune/README.md`, `training/README.md` (roadmap line for SFT)

- [ ] **Step 1: CI.** Keep the light job (data tests only, heavy tests skip via `importorskip`). Add job `train-tests`: Python 3.12, `pip install --index-url https://download.pytorch.org/whl/cpu torch` then `pip install transformers trl peft accelerate tokenizers pyyaml datasketch pytest`, env `HF_HUB_OFFLINE: "1"`, run `python -m pytest -q` in `training`.
- [ ] **Step 2: README.** In `finetune/README.md`: table rows `bangla` ✅ and `sft` ✅; sections "বাংলা ডেটা বানানো" (GPU, `pip install -r finetune/requirements-train.txt`, `python -m finetune bangla --config ...`, then read `review.md` and delete bad rows from `bangla.jsonl` before `sft`) and "SFT চালানো" (`python -m finetune sft --config ...`, `--resume` after a stop, where the adapter lands, Flow needs `quantize_4bit: true`). State plainly that the GPU path has not been run yet.
- [ ] **Step 3: End-to-end check.** Run, in a fresh venv with `requirements-train.txt` minus vllm/bitsandbytes: `HF_HUB_OFFLINE=1 python -m pytest tests/finetune -q`. Expected: all tests pass (98 old + new), nothing skipped.
- [ ] **Step 4: Commit** `git commit -m "Run training tests in CI and document the bangla and sft stages"`
