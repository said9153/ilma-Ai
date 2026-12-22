# Ilma Fine-tune: Export and GPU Run Scripts — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the `export` stage. It obeys the eval gate, merges the final adapter, builds a GGUF with llama.cpp, and makes the Ollama model `ilma-spark:1.0`. It also adds `run_all.sh` and a Dockerfile, so a rented GPU machine runs every stage with one command.

**Architecture:**

- `export` reads `eval/gate.json` (plan 5). It refuses unless the gate passed **and** the final adapter's fingerprint still matches the one eval measured.
- The steps are:
  1. merge: PEFT `merge_and_unload` on a full-precision base
  2. convert: llama.cpp `convert_hf_to_gguf.py`
  3. quantize: `llama-quantize`, when needed
  4. write a `Modelfile`
  5. `ollama create` and a smoke prompt
- External programs run through an injected `Run` callable, so tests need neither llama.cpp nor Ollama.
- `run_all.sh` chains the stages, prepares the Docker images and stops when the gate fails.

**Tech Stack:** Python 3.10+, transformers + PEFT (merge), llama.cpp (convert + quantize), Ollama, bash, Docker, pytest.

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md`, sections 5.1 (`export` → `ilma-spark:1.0`), 5.6 (merge → GGUF Q8_0 for Spark, Q4_K_M for Flow → Modelfile, plus a VPS note: `SPARK_BASE=ilma-spark:1.0`), 5.7 (`run_all.sh` + Dockerfile, HF token only from the environment) and 6 step 8 (a real GPU run only with the user's permission). Previous plans: `…-data-pipeline.md`, `…-sft.md`, `…-sandbox.md`, `…-dpo.md`, `…-eval.md`.

**Decisions this plan makes where the spec is silent or would not work as written:**

1. **The gate cannot be overridden.** There is no `--force`. A failed gate, a missing `gate.json`, or an adapter whose fingerprint differs from `gate.json` all make `export` exit 3 and say why. To ship anyway, change `eval.gate` in the config and run `eval` again, which leaves a record of the decision.
2. **The merge is always full precision** (bf16 on CUDA, float32 on CPU), even for Flow's QLoRA. Merging into a 4-bit base loses precision, and GGUF quantizes afterwards anyway.
3. **The convert step writes Q8_0, F16 or BF16 directly.** Other types (Q4_K_M, Q5_K_M, Q6_K) convert to F16 first, then run `llama-quantize`. The F16 intermediate and the merged folder are deleted afterwards unless `export.keep_merged: true`. A 7B model would otherwise leave about 30 GB behind.
4. **RunPod-style container pods have no Docker daemon**, so `problems`, `execute` and `eval` cannot run their sandbox there. The README asks for a GPU **VM** with Docker and the NVIDIA toolkit. The Dockerfile runs on it with the host's Docker socket and the repo mounted at the same path inside and outside (`-v "$PWD:$PWD" -w "$PWD/training"`, `TMPDIR` under it). The sandbox's `-v src:/src:ro` then names a host path that exists.
5. **`run_all.sh` passes `--resume` to `sft` and `dpo` every time.** It is safe when there is no checkpoint (plans 2 and 4 start fresh then). Re-running the script after a crash therefore continues the run instead of stopping on old checkpoints.
6. **`run_all.sh` prepares the images before any sandbox stage.** It pulls every runner image, then rebuilds `python:3.12-slim` with numpy and `perl:5.40-slim` with Test::Deep under the same tags (plan 5's known gaps). Otherwise the first eval would stop at the reference check.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run from `training/`. CLI: `python -m finetune <stage> --config <yaml>`.
- After this plan, no stage prints `is not implemented yet`.
- Heavy imports (`torch`, `transformers`, `peft`) only inside functions. The light test venv (no torch) must pass, and those tests skip with `pytest.importorskip`.
- No network in tests. llama.cpp, Ollama and `subprocess` are injected (`run: Run`) or faked on `PATH`.
- Every setting lives in YAML under `export:`. Spark defaults are in `configs/spark.yaml`: `model_name: ilma-spark:1.0`, `quant: Q8_0`. Flow's is `Q4_K_M`, written as a comment.
- A Hugging Face token comes only from the environment (`HF_TOKEN`). No script or file writes it.
- No GPU is rented and no paid run is started by this plan (spec 6.8).
- Bangla prose in comments and docs; English identifiers.

## Review Focus

1. **The adapter changed after eval** (retrained, or a different `dpo/adapter` copied in): export refuses with "run eval again" and does not ship an unmeasured model. → Task 1, `test_gate_fingerprint_mismatch_refuses`.
2. **The run stops halfway** (convert crashes, disk full): a re-run with the same adapter skips the finished merge or convert. A new adapter or `quant` starts clean and never mixes in an old GGUF. → Task 3, `test_resume_skips_done_steps`, `test_new_fingerprint_starts_clean`.
3. **llama.cpp or Ollama is missing:** a clear error names `export.llama_cpp_dir` / `LLAMA_CPP_DIR`, or the build command for `llama-quantize`. A missing `ollama` binary is not an error: the GGUF and Modelfile are written, and the report gives the `ollama create` command. → Tasks 2 and 3.
4. **The eval gate fails inside `run_all.sh`:** the script stops with exit 3 before `export`, names the report, and later stages do not run. `FROM=<stage>` restarts in the middle. → Task 4, `test_run_all_stops_on_gate_fail`, `test_run_all_from_stage`.
5. **The Modelfile chat template** must match the Qwen ChatML template the model was trained on (`<|im_start|>role … <|im_end|>`), and `<|im_end|>` must be a stop. Otherwise the served model runs past its turn. → Task 2, `test_modelfile_template_and_stops`.

---

## File Structure

| File | Responsibility |
|---|---|
| `finetune/config.py` | + `ExportConfig`, `Config.export` |
| `finetune/export/__init__.py` | package |
| `finetune/export/gate.py` | `GateError`, `allowed_model(cfg) -> (name, adapter)` |
| `finetune/export/build.py` | `Run`, `merge_adapter`, `to_gguf`, `write_modelfile`, `ollama_create` |
| `finetune/export/stage.py` | `ExportReport`, `run_export` (state, resume, report) |
| `finetune/__main__.py` | `export` CLI |
| `finetune/run_all.sh` | every stage in order, image preparation, `FROM`/`TO` |
| `finetune/Dockerfile` | CUDA + PyTorch + train requirements + llama.cpp + docker CLI |
| `finetune/README.md`, `training/README.md`, `README.md` | export, GPU VM, VPS deploy |
| `.github/workflows/finetune-tests.yml` | `bash -n` + shellcheck for `run_all.sh` |

---

### Task 1: Export config and the gate check

**Files:**
- Modify: `training/finetune/config.py`
- Create: `training/finetune/export/__init__.py`, `training/finetune/export/gate.py`
- Test: `training/tests/finetune/test_export_gate.py`, `training/tests/finetune/test_config.py`

**Interfaces:**
- Consumes: `read_gate(cfg) -> GateResult | None` and `GateResult.fingerprint` (`eval/gate.py`), `fingerprint(cfg, adapter) -> str` (`eval/stage.py`).
- Produces:
  - `ExportConfig(model_name: str = "", quant: str = "Q8_0", llama_cpp_dir: Path | None = None, create: bool = True, smoke_prompt: str = "Write a Python function that adds two numbers.", keep_merged: bool = False, num_ctx: int = 4096, temperature: float = 0.2)`.
    - An empty `model_name` becomes `f"ilma-{cfg.name}:1.0"`.
    - `quant` must be one of `QUANTS = ("F16", "BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")`.
    - A relative `llama_cpp_dir` resolves against the config file.
    - The model name must match `^[a-z0-9][a-z0-9._-]*(:[a-zA-Z0-9._-]+)?$`.
    - `num_ctx` must be ≥ 256 and `temperature` must be in [0, 2]. Otherwise `ConfigError`.
  - `Config.export: ExportConfig`.
  - `class GateError(Exception)` and `allowed_model(cfg) -> tuple[str, Path]` (final model name, adapter path). It raises `GateError` with these messages:
    - "run the eval stage first: … not found"
    - "the release gate failed: " + `"; ".join(reasons)`
    - "the <model> adapter changed since eval … run the eval stage again"

- [ ] **Step 1: Write the failing tests:**
  - `test_export_defaults` (`model_name` from `name`; tiny gives `ilma-tiny:1.0`)
  - `test_export_rejects_bad_quant_and_name` (`quant: Q3`, `model_name: "Ilma Spark"` → `ConfigError`)
  - `test_gate_missing_refuses`
  - `test_gate_failed_refuses` (message includes a reason line)
  - `test_gate_passed_allows` (returns `("dpo", work/dpo/adapter)`, using a `gate.json` written with the real `fingerprint`)
  - `test_gate_fingerprint_mismatch_refuses` (bytes of `adapter_model.safetensors` changed after the gate was written)
  - `test_gate_final_adapter_missing_refuses`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_export_gate.py tests/finetune/test_config.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add export config and refuse export unless the gate passed for this adapter"`

### Task 2: Merge, GGUF, Modelfile and Ollama

**Files:**
- Create: `training/finetune/export/build.py`
- Test: `training/tests/finetune/test_export_build.py`

**Interfaces:**
- Produces:
  - `Run = Callable[[list[str]], None]` (raises `subprocess.CalledProcessError` on a non-zero exit). `default_run(argv)` is `subprocess.run(argv, check=True)`.
  - `class ExportError(Exception)`.
  - `merge_adapter(cfg, adapter: Path, out: Path) -> Path`:
    - `load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=False, seed=cfg.eval.seed)`
    - `PeftModel.from_pretrained` → `merge_and_unload()` → `save_pretrained(out, safe_serialization=True)` + tokenizer `save_pretrained(out)`
    - returns `out`
  - `gguf_name(cfg) -> str`: `ilma-spark:1.0` + `Q8_0` gives `ilma-spark-1.0-q8_0.gguf`.
  - `llama_cpp(cfg) -> Path`: `export.llama_cpp_dir`, else the `LLAMA_CPP_DIR` env variable, else `ExportError` naming both. It must contain `convert_hf_to_gguf.py`.
  - `to_gguf(cfg, merged: Path, out_dir: Path, run: Run) -> Path`:
    - runs `[sys.executable, <llama>/convert_hf_to_gguf.py, merged, "--outfile", <file>, "--outtype", t]`, where `t` is `q8_0`, `bf16` or `f16`
    - for the other quant types, then runs `[<llama-quantize>, f16_file, final_file, quant]`; the quantize binary is the first of `<llama>/build/bin/llama-quantize`, `<llama>/llama-quantize`, or `shutil.which("llama-quantize")`, else `ExportError` with `cmake -B build && cmake --build build --target llama-quantize -j`
    - deletes the F16 file after quantizing
    - returns the final path; a missing output after `run` → `ExportError`
  - `write_modelfile(cfg, gguf: Path, out_dir: Path) -> Path`:
    - `FROM ./<gguf name>` (relative, so the folder can be copied to a VPS)
    - a `TEMPLATE` in ChatML
    - `SYSTEM` = `cfg.system_prompt`, with `"""` escaped or refused
    - `PARAMETER stop "<|im_end|>"`, `PARAMETER stop "<|endoftext|>"`, `PARAMETER num_ctx`, `PARAMETER temperature`
  - `Capture = Callable[[list[str]], str]`; `default_capture(argv)` is `subprocess.run(argv, check=True, capture_output=True, text=True, timeout=600).stdout`.
  - `ollama_create(cfg, modelfile: Path, run: Run, capture: Capture = default_capture) -> str | None`:
    - `shutil.which("ollama")` is None → None, and the report gives the command
    - otherwise runs `["ollama", "create", name, "-f", modelfile]`
    - then, if `smoke_prompt`, captures `ollama run <name> <prompt>` through `capture`; an empty reply → `ExportError`
    - returns the reply

The ChatML template (Ollama Go template) exactly:
```
{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ range .Messages }}<|im_start|>{{ .Role }}
{{ .Content }}<|im_end|>
{{ end }}<|im_start|>assistant
```

- [ ] **Step 1: Write the failing tests:**
  - `test_merge_tiny_matches_adapter_outputs` (importorskip `peft`; a tiny adapter with nonzero LoRA B; logits of the merged folder loaded with `AutoModelForCausalLM` equal the PeftModel's within 1e-4; tokenizer files exist)
  - `test_gguf_name`
  - `test_to_gguf_q8_direct` (fake run records argv and creates the outfile; one call, `--outtype q8_0`)
  - `test_to_gguf_q4_quantizes_and_removes_f16` (two calls, F16 file gone)
  - `test_llama_cpp_missing_errors` (message names `export.llama_cpp_dir` and `LLAMA_CPP_DIR`)
  - `test_quantize_binary_missing_errors`
  - `test_modelfile_template_and_stops` (exact template, both stops, relative `FROM`, system prompt present)
  - `test_ollama_missing_returns_none` (PATH without ollama)
  - `test_ollama_create_and_smoke` (a fake `ollama` script on PATH writes its argv to a file and prints a reply)
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_export_build.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: PASS (merge test skipped in the light venv).
- [ ] **Step 5: Commit** `git commit -m "Merge the adapter, build the GGUF and the Ollama Modelfile"`

### Task 3: The export stage and CLI

**Files:**
- Create: `training/finetune/export/stage.py`
- Modify: `training/finetune/__main__.py`, `training/tests/finetune/test_full_run.py`
- Test: `training/tests/finetune/test_export_stage.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `ExportReport(model_name: str, final_model: str, gguf: Path, size_bytes: int, sha256: str, modelfile: Path, created: bool, smoke_reply: str | None)`.
  - `run_export(cfg, run: Run = default_run) -> ExportReport`:
    1. `allowed_model` (refusals raise `GateError`)
    2. `export/state.json` holds `{fingerprint, quant, model_name, done: [...]}`. Any difference → empty `work_dir/export` first.
    3. Steps `merge` → `gguf` → `modelfile` → `ollama`. A step in `done` whose output exists is skipped. Each step is appended to `done` after it finishes.
    4. The merged folder is deleted after `gguf` unless `keep_merged`.
    5. Writes `export/report.md` and `export/export.json`. The report has the gate summary (final model, averages, fingerprint), the file, size and sha256, and the VPS steps:
       - copy the folder
       - `ollama create <name> -f Modelfile`
       - set `SPARK_BASE=<name>` in `.env`
       - `docker compose up -d`
  - CLI `export`: exit 0 done, 3 on `GateError` (message first, then `see <work_dir>/eval/report.md`), 1 on `ExportError`, `ConfigError`, `ImportError` or `CalledProcessError`.
- [ ] **Step 1: Write the failing tests:**
  - `test_export_runs_all_steps` (importorskip `peft`; tiny with a passed gate; fake run; GGUF, Modelfile, report and `export.json` with sha256 exist; merged folder deleted)
  - `test_resume_skips_done_steps` (the second run makes no convert call)
  - `test_new_fingerprint_starts_clean` (the adapter changes → gate refuses; after a new gate with the new fingerprint, the old GGUF is gone before the convert)
  - `test_export_refuses_failed_gate` (no merge happens)
  - CLI `test_export_cli_gate_failed_exits_3`, `test_export_cli_without_llama_cpp_exits_1`
  - `test_tiny_full_run` gains: `run_export` raises `GateError`, or the export succeeds with a fake run when the gate passed, and either way no GGUF exists for a failed gate
  - remove `test_unimplemented_stage_exits_2`
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_export_stage.py tests/finetune/test_cli.py tests/finetune/test_full_run.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the suite in both venvs. Expected: PASS.
- [ ] **Step 5: Commit** `git commit -m "Add the export stage: gate, merge, GGUF and Ollama model"`

### Task 4: run_all.sh, Dockerfile, configs, docs and CI

**Files:**
- Create: `training/finetune/run_all.sh` (executable), `training/finetune/Dockerfile`
- Modify: `training/finetune/configs/spark.yaml`, `training/finetune/configs/tiny.yaml`, `training/finetune/README.md`, `training/README.md`, `README.md`, `.github/workflows/finetune-tests.yml`
- Test: `training/tests/finetune/test_run_all.py`

**Interfaces:**
- `run_all.sh [config]`, default `finetune/configs/spark.yaml`, run from `training/`. `set -euo pipefail`. Environment variables:
  - `PYTHON` (default `python`)
  - `FROM` / `TO` (stage names; unknown → exit 2)
  - `SKIP_IMAGES=1`
  - `HF_TOKEN` (only checked: a warning if empty)
- Stage order: `data bangla sft problems sample execute dpo eval export`. `sft` and `dpo` get `--resume`. Each stage logs to `<work_dir>/logs/<stage>.log` through `tee`; `work_dir` is read with `$PYTHON -c` from the config.
- `eval` exit 3 → print `release gate failed: see <work_dir>/eval/report.md`, exit 3, `export` does not run. Any other non-zero → exit with it, naming the stage and log.
- Image preparation runs before the first of `problems/execute/eval` in range, unless `SKIP_IMAGES=1`:
  - `docker pull` every runner image
  - the two same-tag rebuilds (numpy, Test::Deep)
- Dockerfile:
  - `FROM pytorch/pytorch:<2.x>-cuda12.x-cudnn9-devel`, with `# verify on hub.docker.com` above it
  - installs `docker.io` CLI, git, cmake and build-essential
  - `ARG LLAMA_CPP_REF` clones llama.cpp, builds `llama-quantize` and pip installs its convert requirements; `ENV LLAMA_CPP_DIR=/opt/llama.cpp`
  - installs Ollama with its install script
  - `pip install -r finetune/requirements-train.txt`
  - `WORKDIR` is not baked in; the README gives the `docker run` line from decision 4
  - no token
- [ ] **Step 1: Write the failing tests** (a fake `python` on PATH that records `$@` to a file and exits with a code chosen per stage through an env variable):
  - `test_run_all_order_and_resume` (all 9 stages in order; `sft` and `dpo` have `--resume`)
  - `test_run_all_stops_on_gate_fail` (eval exits 3 → script exit 3, no export call, message names `eval/report.md`)
  - `test_run_all_from_stage` (`FROM=dpo` runs `dpo eval export` only)
  - `test_run_all_unknown_stage_exits_2`
  - `test_run_all_stage_error_names_log`
  - `test_run_all_never_prints_token` (`HF_TOKEN=secret123` never appears in output or logs)

  Use `SKIP_IMAGES=1` and `bash` from PATH; skip on Windows.
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_run_all.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement** the script and Dockerfile. Configs:
  - spark: `export: {model_name: ilma-spark:1.0, quant: Q8_0, …}`, with Bangla comments and `# Flow: Q4_K_M`
  - tiny: `export: {create: false}`
- [ ] **Step 4: Docs:**
  - `finetune/README.md`:
    - stage table: `export` ✅
    - section "Export আর Ollama": the gate rule and why there is no force, quant choices, outputs, resume, VPS steps
    - section "GPU মেশিনে পুরো রান": a VM with Docker + NVIDIA toolkit (not a container pod; why); `docker build` / `docker run` lines; `HF_TOKEN` from the environment; `FROM`/`TO`; cost note: ask before renting
  - `training/README.md` roadmap: export and scripts written, GPU run pending.
  - root `README.md`: one line about `SPARK_BASE=ilma-spark:1.0`.
- [ ] **Step 5: CI:** in the offline `test` job, run `bash -n training/finetune/run_all.sh` plus `shellcheck` (preinstalled on ubuntu-latest).
- [ ] **Step 6: Verify:** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest -q` (training venv), `python -m pytest -q` (light venv), and `bash -n finetune/run_all.sh`. Expected: all pass.
- [ ] **Step 7: Commit** `git commit -m "Add run_all.sh, the GPU Dockerfile and export docs"`
