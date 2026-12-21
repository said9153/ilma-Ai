# Ilma Fine-tune: Sandbox and Execute Stage — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run model-written solutions against their tests in an isolated Docker container per solution, in 17 programming languages, and record pass / fail / timeout / error for each — the `execute` stage that later feeds DPO.

**Architecture:** `finetune/sandbox/` holds three small pieces: a table of language runners (image, file name, command, extra time), program assembly (pull the solution's code block out of a model answer and append the problem's tests), and backends that run a program and return a `RunResult`. The Docker backend starts one container per program with no network, a non-root user, CPU/RAM/PID/time limits, a read-only root and `--rm`; a timed-out container is killed by name. A local backend runs the same runner commands in a network-less `unshare` namespace under `timeout` (no memory or process limits: `prlimit --as` breaks the JVM, Node and Go, which reserve large virtual memory); it exists only for tests on machines without Docker images and refuses to run unless `ILMA_UNSAFE_LOCAL_SANDBOX=1` is set. `finetune/execute/stage.py` reads `samples.jsonl`, runs samples in parallel, appends to `results.jsonl` (resumable) and writes a per-language report.

**Tech Stack:** Python 3.10+ standard library only (`subprocess`, `concurrent.futures`, `tempfile`, `shutil`), Docker Engine ≥ 24 on the GPU machine, official Docker Library images (plus Microsoft's .NET SDK image), pytest. Verified on this machine: Docker 29.9 daemon starts, but image pulls are blocked here (Docker Hub 429, ECR "data limit"), so real-container tests run in CI only; `unshare -rn` gives a network-less namespace; local toolchains exist for Python, Node 22 (`--experimental-strip-types` runs TypeScript), GCC/G++, Go 1.24, Rust 1.97, Java 21 (`java Main.java`), Ruby, PHP, Perl, Bash.

**Spec:** `docs/superpowers/specs/2026-12-21-ilma-code-finetune-design.md` (section 5.4 "Sandbox", 5.8 "Sandbox-এর test"; work order step 4). Previous plans: `…-ilma-finetune-data-pipeline.md`, `…-ilma-finetune-sft.md`.

**Scope:** sandbox + `execute`. Not in scope (plan 4): building `problems.jsonl`, the `sample` stage that writes `samples.jsonl`, pairing and DPO. This plan fixes the `samples.jsonl` row format so plan 4 writes exactly that.

## Global Constraints

- All code under `training/finetune/`; tests under `training/tests/finetune/`; run from `training/`.
- CLI: `python -m finetune execute --config <yaml>` works after this plan; `sample`, `dpo`, `eval`, `export` still exit 2 with `stage '<name>' is not implemented yet`.
- Spec safety rules for every container (5.4, from the roadmap): **network off, not root, CPU / RAM / time limits, container removed at the end.** Concretely: `--network none`, `--user 65534:65534`, `--cpus`, `--memory` (and `--memory-swap` equal to it), `--pids-limit`, `--read-only` with a `--tmpfs /tmp:rw,exec,nosuid,size=<n>m`, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--rm`, a unique `--name`, and `docker kill <name>` when time runs out.
- Languages at start (spec: "প্রায় ২০টা"): python, javascript, typescript, java, c, c++, c#, go, rust, php, ruby, shell, perl, r, julia, swift, dart — 17, all with official images. Kotlin, Scala and Lua have no official Docker Library image; they are left for later (spec: "পরে runner যোগ করলেই আরও ভাষা").
- Language names are the data stage's canonical names (`finetune.data.languages.canonical`): `c++`, `c#`, `shell`, not `cpp`/`csharp`/`bash`.
- An infrastructure failure (`error`: Docker missing, image missing, container start failure) is never counted as `fail` — a wrong `fail` would create a false "bad" example for DPO.
- Every setting in YAML under `sandbox:`; no network in tests; heavy imports none (stdlib only).
- Code comments and docs: Bangla prose, English identifiers.

## Review Focus

1. **A solution that loops forever or forks endlessly** → `timeout`, the container is killed and gone (`docker ps -a` shows nothing left), and the run continues with the next sample.
2. **A solution that tries the network** (`urllib.request.urlopen`, `curl`) → cannot connect; the test then fails normally — no hang, no `error`.
3. **Docker not installed, daemon down, or image not pulled** → every sample in that language is `error` with the Docker message, never `fail`; `execute` exits 1 before running anything if `docker version` fails.
4. **A model answer with no code block, a code block in another language, or several blocks** → `no_code` when nothing matches; the first block whose tag matches the language (or an untagged block) is used otherwise.
5. **Huge output or a crash mid-run of `execute`** → stdout/stderr stored truncated to `output_chars`; re-running `execute` skips samples already in `results.jsonl`.

---

## File Structure

| File | Responsibility |
|---|---|
| `training/finetune/config.py` | + `SandboxConfig`, `Config.sandbox` |
| `training/finetune/sandbox/__init__.py` | empty |
| `training/finetune/sandbox/runners.py` | `Runner`, `RUNNERS`, `runner_for` |
| `training/finetune/sandbox/program.py` | `extract_code`, `build_program` |
| `training/finetune/sandbox/backend.py` | `RunResult`, `docker_command`, `DockerBackend`, `LocalBackend`, `docker_available` |
| `training/finetune/execute/__init__.py` | empty |
| `training/finetune/execute/stage.py` | `Sample`, `run_execute`, `ExecuteReport` |
| `training/finetune/__main__.py` | wire `execute` |
| `training/finetune/configs/{tiny,spark}.yaml` | `sandbox:` section |
| `training/tests/finetune/sandbox_cases.py` | per-language correct / wrong solution + tests |
| `training/tests/finetune/test_{runners,program,backend,execute}.py` | tests |
| `.github/workflows/finetune-tests.yml` | + `sandbox-tests` job with Docker |
| `training/finetune/README.md` | `execute` docs |

---

### Task 1: Config and language runners

**Files:**
- Modify: `training/finetune/config.py`, `training/finetune/configs/tiny.yaml`, `training/finetune/configs/spark.yaml`
- Create: `training/finetune/sandbox/__init__.py`, `training/finetune/sandbox/runners.py`
- Test: `training/tests/finetune/test_config.py`, `training/tests/finetune/test_runners.py`

**Interfaces:**
- Produces:
  - `SandboxConfig` (frozen): `backend: Literal["docker","local"]="docker"`, `registry: str="docker.io/library"`, `timeout_s: int=10`, `memory_mb: int=512`, `cpus: float=1.0`, `pids: int=128`, `tmpfs_mb: int=256`, `workers: int=8`, `output_chars: int=2000`. `Config.sandbox` (optional in YAML).
  - `Runner(language: str, image: str, filename: str, command: str, extra_s: int = 0, env: dict[str, str] = {})` (frozen). `image` is a name inside the registry (`python:3.12-slim`) unless it contains a `/` with a dot in the first part (`mcr.microsoft.com/dotnet/sdk:8.0`), which is used as is.
  - `RUNNERS: dict[str, Runner]` — keys exactly the 17 canonical names. Values (image · file · command · extra_s):

    | language | image | file | command | extra_s |
    |---|---|---|---|---|
    | python | `python:3.12-slim` | `main.py` | `python3 main.py` | 0 |
    | javascript | `node:22-slim` | `main.js` | `node main.js` | 0 |
    | typescript | `node:22-slim` | `main.ts` | `node --experimental-strip-types --no-warnings main.ts` | 2 |
    | java | `eclipse-temurin:21-jdk` | `Main.java` | `java Main.java` | 15 |
    | c | `gcc:14` | `main.c` | `gcc -O2 -o main main.c -lm && ./main` | 10 |
    | c++ | `gcc:14` | `main.cpp` | `g++ -O2 -std=c++17 -o main main.cpp && ./main` | 10 |
    | c# | `mcr.microsoft.com/dotnet/sdk:8.0` | `Program.cs` | `dotnet new console -o p --force >/dev/null && cp Program.cs p/ && dotnet run --project p` | 45 |
    | go | `golang:1.23` | `main.go` | `go run main.go` | 15 |
    | rust | `rust:1.83-slim` | `main.rs` | `rustc -O -o main main.rs && ./main` | 20 |
    | php | `php:8.3-cli` | `main.php` | `php main.php` | 0 |
    | ruby | `ruby:3.3-slim` | `main.rb` | `ruby main.rb` | 0 |
    | shell | `bash:5.2` | `main.sh` | `bash main.sh` | 0 |
    | perl | `perl:5.40-slim` | `main.pl` | `perl main.pl` | 0 |
    | r | `r-base:4.4.2` | `main.r` | `Rscript main.r` | 5 |
    | julia | `julia:1.11` | `main.jl` | `julia main.jl` | 20 |
    | swift | `swift:6.0` | `main.swift` | `swiftc -O -o main main.swift && ./main` | 30 |
    | dart | `dart:3.5` | `main.dart` | `dart run main.dart` | 10 |

    Common env for all: `HOME=/tmp/work`; go adds `GOCACHE=/tmp/work/.gocache, GOPATH=/tmp/work/go, GOFLAGS=-mod=mod`; c# adds `DOTNET_CLI_TELEMETRY_OPTOUT=1, DOTNET_NOLOGO=1, DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1`; julia adds `JULIA_DEPOT_PATH=/tmp/work/.julia`.
  - `runner_for(language: str | None) -> Runner | None` — canonicalises with `finetune.data.languages.canonical` first.
  - `image_ref(runner: Runner, registry: str) -> str`.

- [ ] **Step 1: Write the failing tests.** `test_config.py`: `test_sandbox_defaults` (`cfg.sandbox == SandboxConfig()`, `timeout_s == 10`, `backend == "docker"`), `test_sandbox_rejects_bad_values` (parametrized `backend: podman`, `timeout_s: 0`, `memory_mb: 32`, `workers: 0`, `output_chars: -1` → `ConfigError` naming `sandbox.<key>`). `test_runners.py`: `test_seventeen_languages` (set of keys equals the 17 names above), `test_runner_for_aliases` (`"cpp"`, `"C++"`, `"csharp"`, `"bash"`, `"golang"` → runners for `c++`, `c++`, `c#`, `shell`, `go`; `"kotlin"` and `None` → `None`), `test_image_ref` (`python` + `"public.ecr.aws/docker/library"` → `"public.ecr.aws/docker/library/python:3.12-slim"`; `c#` keeps `mcr.microsoft.com/dotnet/sdk:8.0` whatever the registry), `test_every_runner_writes_to_its_file` (each `command` mentions its `filename`), `test_home_is_writable_tmp` (every runner's env has `HOME=/tmp/work`).
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_config.py tests/finetune/test_runners.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** `SandboxConfig` (+ validation: `memory_mb >= 64`, `tmpfs_mb >= 16`, `cpus > 0`, others `>= 1`, `output_chars >= 0`) and `runners.py`. YAML: `tiny.yaml` → `sandbox: {backend: local, timeout_s: 5, workers: 2}`; `spark.yaml` → defaults written out with Bangla comments, plus a comment that `registry: public.ecr.aws/docker/library` is a mirror if Docker Hub rate-limits.
- [ ] **Step 4: Run** `python -m pytest tests/finetune -q` — Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Add sandbox settings and runners for 17 languages"`

### Task 2: Program assembly

**Files:**
- Create: `training/finetune/sandbox/program.py`
- Test: `training/tests/finetune/test_program.py`

**Interfaces:**
- Consumes: `finetune.data.quality.extract_code_blocks`, `finetune.data.languages.canonical`
- Produces:
  - `extract_code(response: str, language: str) -> str | None` — the first fenced block whose tag canonicalises to `language`; if none, the first untagged block; else `None`. Tags are compared after `canonical()` (so ```` ```py ```` matches `python`, ```` ```sh ```` matches `shell`).
  - `build_program(code: str, tests: str) -> str` — `code.rstrip() + "\n\n" + tests.strip() + "\n"`.

- [ ] **Step 1: Write the failing tests:** `test_picks_matching_block` (a ```` ```text ```` block then a ```` ```python ```` block → the python code), `test_alias_tags_match` (```` ```py ```` for python, ```` ```cpp ```` for `c++`, ```` ```sh ```` for `shell`), `test_untagged_block_used_when_no_match`, `test_first_of_several_matching_blocks`, `test_no_code_returns_none` (plain prose; and a lone ```` ```javascript ```` block when language is `python`), `test_build_program_joins_with_blank_line` (`build_program("def f():\n  return 1\n\n", "\nassert f() == 1\n") == "def f():\n  return 1\n\nassert f() == 1\n"`).
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_program.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** — Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Extract solution code from model answers and append tests"`

### Task 3: Backends

**Files:**
- Create: `training/finetune/sandbox/backend.py`, `training/tests/finetune/sandbox_cases.py`
- Test: `training/tests/finetune/test_backend.py`

**Interfaces:**
- Consumes: `SandboxConfig`, `Runner`, `image_ref`
- Produces:
  - `RunResult(status: Literal["pass","fail","timeout","error"], exit_code: int | None, stdout: str, stderr: str, seconds: float)` — `stdout`/`stderr` truncated to `output_chars` (keep the end, prefix `…[truncated]\n`).
  - `docker_command(runner: Runner, src_dir: Path, name: str, cfg: SandboxConfig) -> list[str]` — pure; argv for `docker run` with every flag from Global Constraints, `-v <src_dir>:/src:ro`, `-w /tmp/work`, `-e` per env item, image from `image_ref`, then `sh -c "mkdir -p /tmp/work && cp -r /src/. /tmp/work/ && cd /tmp/work && <command>"`.
  - `class Backend(Protocol): def run(self, runner: Runner, program: str) -> RunResult`
  - `DockerBackend(cfg: SandboxConfig)` — writes `program` to `<tmp>/<runner.filename>`, runs `docker_command` with `subprocess.run(timeout=cfg.timeout_s + runner.extra_s)`; on `TimeoutExpired` → `docker kill <name>` (and `docker rm -f <name>`), status `timeout`; exit 0 → `pass`; Docker's own failures (exit 125/126/127 from `docker run`, or `FileNotFoundError` for the `docker` binary) → `error`; other non-zero → `fail`.
  - `LocalBackend(cfg: SandboxConfig)` — raises `RuntimeError("local sandbox is for tests only: set ILMA_UNSAFE_LOCAL_SANDBOX=1")` in `__init__` unless that env var is `1`. Runs the runner's command with `bash -c` in a fresh temp dir (also used as `HOME` and in place of `/tmp/work` in env values) under `unshare -rn` (skip `unshare` if unavailable, logging a warning) and `timeout -s KILL <seconds>`; no memory/process limits (test-only backend; real limits live in Docker); exit 137 from timeout → `timeout`; a missing toolchain (exit 127) → `error`.
  - `docker_available() -> str | None` — `None` when `docker version` succeeds, else the error text.
- `sandbox_cases.py`: `CASES: dict[str, tuple[str, str, str]]` — per language `(solution_code, passing_tests, failing_tests)` for a tiny `add(a, b)` function; tests exit non-zero on a wrong answer (assert / throw / `exit 1`). All 17 languages.

- [ ] **Step 1: Write the failing tests** (`test_backend.py`):
  - `test_docker_command_has_every_safety_flag`: for the python runner, argv contains `--network none`, `--user 65534:65534`, `--read-only`, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--rm`, `--memory 512m`, `--memory-swap 512m`, `--cpus 1.0`, `--pids-limit 128`, `--tmpfs /tmp:rw,exec,nosuid,size=256m`, `--name <name>`, `-v <src>:/src:ro`, and the image `docker.io/library/python:3.12-slim`.
  - `test_docker_command_env`: go runner argv has `-e GOCACHE=/tmp/work/.gocache`.
  - `test_truncates_output`: `RunResult` made through the helper with 5000 chars and `output_chars=100` keeps the last 100 chars after the marker.
  - `test_docker_missing_is_error`: `DockerBackend` with `PATH` emptied (monkeypatch) → status `error`, never `fail`.
  - `test_docker_timeout_kills_container`: monkeypatch `subprocess.run` so the first call raises `TimeoutExpired`; assert a later call was `["docker", "kill", <same name>]` and status is `timeout`.
  - `test_local_refuses_without_env`: no env var → `RuntimeError` with `tests only`.
  - Local backend, parametrized over `CASES` languages whose first command word exists on this machine (`shutil.which`), else `pytest.skip`: `test_local_pass[<lang>]` → `pass`; `test_local_fail[<lang>]` → `fail`.
  - `test_local_timeout`: python `while True: pass` with `timeout_s: 1` → `timeout` within 5 s.
  - `test_local_no_network`: python program that connects to `1.1.1.1:80` and exits 3 on `OSError` → `fail` with exit code 3 (skip if `unshare -rn true` fails).
  - Docker integration, parametrized over all 17 `CASES`, skipped unless `ILMA_DOCKER_TESTS=1`: `test_docker_pass[<lang>]`, `test_docker_fail[<lang>]`; plus `test_docker_no_network`, `test_docker_timeout_leaves_no_container` (after a `while True` program, `docker ps -a --filter name=ilma-sbx-` is empty), `test_docker_runs_as_nobody` (python prints `os.getuid()` → `65534`).
- [ ] **Step 2: Run** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest tests/finetune/test_backend.py -q` — Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `backend.py` and `sandbox_cases.py` (container names `ilma-sbx-<uuid4 hex[:12]>`).
- [ ] **Step 4: Run** the same command — Expected: pure/mocked tests pass; local pass/fail pass for python, javascript, typescript, java, c, c++, go, rust, php, ruby, shell, perl and skip the rest; Docker tests skipped.
- [ ] **Step 5: Commit** `git commit -m "Add Docker and test-only local sandbox backends"`

### Task 4: `execute` stage

**Files:**
- Create: `training/finetune/execute/__init__.py`, `training/finetune/execute/stage.py`
- Modify: `training/finetune/__main__.py`
- Test: `training/tests/finetune/test_execute.py`, `training/tests/finetune/test_cli.py`

**Interfaces:**
- Consumes: `runner_for`, `extract_code`, `build_program`, `Backend`, `RunResult`, `DockerBackend`, `LocalBackend`, `docker_available`, `EmptyStageError`
- Produces:
  - **`samples.jsonl` row (written by plan 4's `sample` stage):** `{"id": str, "problem_id": str, "language": str, "prompt": str, "response": str, "tests": str}`; `id` unique per sample.
  - **`results.jsonl` row:** the sample's `id`, `problem_id`, `language`, plus `status` (`pass|fail|timeout|error|no_code|unsupported`), `exit_code`, `seconds`, `stdout`, `stderr`.
  - `ExecuteReport(total: int, done_before: int, by_language: dict[str, dict[str, int]])` — counts per status per language.
  - `run_execute(cfg: Config, backend: Backend) -> ExecuteReport` — reads `work_dir/sample/samples.jsonl` (missing → `EmptyStageError("run the sample stage first: <path> not found")`); skips ids already in `work_dir/execute/results.jsonl`; `unsupported` when `runner_for` is `None`, `no_code` when `extract_code` is `None`, otherwise runs `build_program` on the backend; parallel with `ThreadPoolExecutor(cfg.sandbox.workers)`; each result appended (one line, flushed) as soon as it finishes under a lock; writes `report.json` and `report.md` (language × status table) from the full `results.jsonl`.
  - `make_backend(cfg: Config) -> Backend` — `DockerBackend` or `LocalBackend` by `cfg.sandbox.backend`.

- [ ] **Step 1: Write the failing tests** (`test_execute.py`, using a `FakeBackend` that returns a status chosen by a marker in the program text, and `make_config`/`write_rows` from `conftest.py`):
  - `test_statuses_recorded`: four samples → `pass`, `fail`, `no_code` (answer without code), `unsupported` (language `kotlin`); `results.jsonl` has 4 rows with those statuses; `report.by_language["python"]["pass"] == 1`.
  - `test_program_is_code_plus_tests`: the fake receives exactly `build_program(<code from answer>, <tests>)`.
  - `test_error_is_not_fail`: fake returns `error` → counted as `error`, `fail == 0`.
  - `test_rerun_skips_done`: run twice → second run calls the backend 0 times, `done_before == 4`.
  - `test_results_written_as_they_finish`: fake raises on the 3rd call → `results.jsonl` keeps the 2 finished rows.
  - `test_missing_samples_raises`: → `EmptyStageError` with `run the sample stage first`.
  - `test_report_md_table`: contains `| python |` and a `pass` column.
  - `test_end_to_end_local` (skip unless `unshare` and `python3` exist; sets `ILMA_UNSAFE_LOCAL_SANDBOX=1`): one correct and one wrong python sample through `make_backend` with `backend: local` → `pass` and `fail`.
  - `test_cli.py`: `test_execute_without_docker_exits_1` (monkeypatch `finetune.sandbox.backend.docker_available` → `"no docker"`, config `backend: docker`, samples present → exit 1, stderr has `docker is not available`); replace `test_unimplemented_stage_exits_2`'s stage name if it uses `execute` (it uses `sample`: keep).
- [ ] **Step 2: Run** `python -m pytest tests/finetune/test_execute.py tests/finetune/test_cli.py -q` — Expected: new tests FAIL.
- [ ] **Step 3: Implement** `stage.py`; in `__main__.py` dispatch `execute`: load config; if backend is `docker` and `docker_available()` returns text → `error: docker is not available: <text>`, exit 1; `LocalBackend`'s `RuntimeError` → exit 1 with its message; `EmptyStageError` → exit 1; print the per-language table and the `report.md` path.
- [ ] **Step 4: Run** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest tests/finetune -q` — Expected: all pass (Docker tests skipped).
- [ ] **Step 5: Commit** `git commit -m "Add the execute stage: run samples in the sandbox, resumable"`

### Task 5: CI with real containers, docs

**Files:**
- Modify: `.github/workflows/finetune-tests.yml`, `training/finetune/README.md`, `training/README.md` (roadmap note)

- [ ] **Step 1: CI.** Add job `sandbox-tests` (ubuntu-latest has Docker): Python 3.12, `pip install pyyaml datasketch pytest`, pre-pull every image from `RUNNERS` with a small script (`python -c "from finetune.sandbox.runners import RUNNERS, image_ref; print('\n'.join(sorted({image_ref(r, 'docker.io/library') for r in RUNNERS.values()})))" | xargs -n1 docker pull -q`, working dir `training`), then `ILMA_DOCKER_TESTS=1 python -m pytest tests/finetune/test_backend.py -q`.
- [ ] **Step 2: README.** `finetune/README.md`: table row `execute` ✅ (Docker; GPU machine or any Linux with Docker); section "কোড চালিয়ে দেখা (`execute`)": what it reads/writes, the safety rules in plain Bangla, the 17 languages, how to pre-pull images, the `registry` mirror option, re-running after a crash, and that the local backend is test-only. State plainly that real containers were not run on the development machine (image pulls blocked) and are checked by the CI job.
- [ ] **Step 3: Verify.** `ILMA_UNSAFE_LOCAL_SANDBOX=1 python -m pytest -q` with the training venv, and `python -m pytest -q` with the light venv (no torch). Expected: all pass; Docker-only tests skipped; no test leaves a container or temp dir behind (`docker ps -a --filter name=ilma-sbx-` empty).
- [ ] **Step 4: Commit** `git commit -m "Run real-container sandbox tests in CI and document execute"`
