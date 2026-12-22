import pytest

from finetune.__main__ import main

TINY = "finetune/configs/tiny.yaml"


def test_unknown_stage_errors():
    with pytest.raises(SystemExit) as e:
        main(["fly", "--config", TINY])
    assert e.value.code == 2


def test_bangla_stage_without_gpu_exits_1(make_config, write_rows, monkeypatch, capsys):
    from finetune.bangla import stage

    from .conftest import row

    def no_vllm(cfg):
        raise ImportError("vllm")
    monkeypatch.setattr(stage, "vllm_generate", no_vllm)
    write_rows("data/sft.jsonl", [row(0)])
    assert main(["bangla", "--config", str(make_config())]) == 1
    assert "vllm is not installed" in capsys.readouterr().err


def test_sft_stage_runs_on_tiny(make_config, write_rows, capsys):
    pytest.importorskip("trl")
    from .conftest import row
    write_rows("data/sft.jsonl", [row(i) for i in range(4)])
    write_rows("data/val.jsonl", [row(9)])
    assert main(["sft", "--config", str(make_config())]) == 0
    assert "adapter:" in capsys.readouterr().out


def test_sft_before_data_exits_1(make_config, capsys):
    pytest.importorskip("trl")
    assert main(["sft", "--config", str(make_config())]) == 1
    assert "run the data stage first" in capsys.readouterr().err


def test_resume_decision_is_shown(make_config, write_rows, capsys):
    """I2: --resume কী করল, CLI ব্যবহারকারী দেখতে পায়।"""
    pytest.importorskip("trl")
    from .conftest import row
    write_rows("data/sft.jsonl", [row(i) for i in range(4)])
    assert main(["sft", "--config", str(make_config()), "--resume"]) == 0
    assert "no checkpoint found, starting fresh" in capsys.readouterr().err


def test_old_checkpoints_exit_1(make_config, write_rows, capsys):
    pytest.importorskip("trl")
    from .conftest import row
    write_rows("data/sft.jsonl", [row(i) for i in range(4)])
    cfg = str(make_config())
    assert main(["sft", "--config", cfg]) == 0
    assert main(["sft", "--config", cfg]) == 1
    assert "--resume" in capsys.readouterr().err


def test_execute_without_docker_exits_1(make_config, write_rows, monkeypatch, capsys):
    from finetune.sandbox import backend
    monkeypatch.setattr(backend, "docker_available", lambda: "no docker")
    write_rows("sample/samples.jsonl", [{"id": "a", "problem_id": "p", "language": "python",
                                         "prompt": "", "response": "```python\nx=1\n```", "tests": ""}])
    assert main(["execute", "--config", str(make_config("sandbox: {backend: docker}"))]) == 1
    assert "docker is not available: no docker" in capsys.readouterr().err


def test_execute_local_runs(make_config, write_rows, monkeypatch, capsys):
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    write_rows("sample/samples.jsonl", [{"id": "a", "problem_id": "p", "language": "python",
                                         "prompt": "", "response": "```python\nx=1\n```", "tests": "assert x == 1"}])
    assert main(["execute", "--config", str(make_config("sandbox: {backend: local}"))]) == 0
    out = capsys.readouterr().out
    assert "python" in out and "report.md" in out


def test_execute_local_without_env_exits_1(make_config, write_rows, monkeypatch, capsys):
    monkeypatch.delenv("ILMA_UNSAFE_LOCAL_SANDBOX", raising=False)
    write_rows("sample/samples.jsonl", [{"id": "a", "problem_id": "p", "language": "python",
                                         "prompt": "", "response": "", "tests": ""}])
    assert main(["execute", "--config", str(make_config("sandbox: {backend: local}"))]) == 1
    assert "tests only" in capsys.readouterr().err


def test_execute_missing_image_exits_1(make_config, write_rows, monkeypatch, capsys):
    # image আগে থেকে না থাকলে কিছু না চালিয়েই থামে (না হলে প্রতিটা sample timeout/error হতো)
    from finetune.sandbox import backend
    monkeypatch.setattr(backend, "docker_available", lambda: None)
    monkeypatch.setattr(backend, "missing_images", lambda refs: [r for r in refs if "swift" in r])
    write_rows("sample/samples.jsonl", [{"id": "a", "problem_id": "p", "language": "swift",
                                         "prompt": "", "response": "", "tests": ""}])
    assert main(["execute", "--config", str(make_config("sandbox: {backend: docker}"))]) == 1
    err = capsys.readouterr().err
    assert "docker.io/library/swift:6.0" in err and "docker pull" in err


def test_problems_cli_without_docker_exits_1(make_config, monkeypatch, capsys):
    from finetune.sandbox import backend
    monkeypatch.setattr(backend, "docker_available", lambda: "no docker")
    assert main(["problems", "--config", str(make_config("sandbox: {backend: docker}"))]) == 1
    assert "docker is not available: no docker" in capsys.readouterr().err


@pytest.fixture
def tiny_adapter(tmp_path):
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    from finetune.tiny_model import build_tiny
    model, _ = build_tiny(0)
    path = tmp_path / "work" / "sft" / "adapter"
    get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear")).save_pretrained(str(path))
    return path


def test_sample_cli_tiny(make_config, tiny_adapter, capsys):
    from finetune.problems.schema import Problem, append_problems
    cfg = make_config("sample: {engine: hf, n: 2, max_tokens: 16}")
    probs = [Problem(id=f"ps:{i}:python", source="ps", language="python", prompt="Add.", tests="assert add(1,2)==3",
                     entry_point="add", signature=None, reference=None, origin=None) for i in range(2)]
    append_problems(tiny_adapter.parents[1] / "problems" / "problems.jsonl", probs)
    assert main(["sample", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "written" in out
    path = tiny_adapter.parents[1] / "sample" / "samples.jsonl"
    assert not path.exists() or len(path.read_text().splitlines()) <= 4


def test_sample_cli_without_adapter_exits_1(make_config, capsys):
    assert main(["sample", "--config", str(make_config("sample: {engine: hf}"))]) == 1
    assert "run the" in capsys.readouterr().err


def test_dpo_cli_tiny(make_config, tiny_adapter, capsys):
    pytest.importorskip("trl")
    from finetune.config import load_config

    from .test_pairs import make
    path = make_config("dpo: {max_steps: 1, bf16: false, batch_size: 1, grad_accum: 1, max_length: 128, "
                       "val_fraction: 0}")
    make(load_config(path), {f"p{i}:python": [("good", "pass"), ("bad", "fail")] for i in range(2)})
    assert main(["dpo", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert "pairs_train" in out and "adapter:" in out


def test_dpo_cli_without_sft_adapter_exits_1(make_config, capsys):
    pytest.importorskip("trl")
    assert main(["dpo", "--config", str(make_config())]) == 1
    assert "run the sft stage first" in capsys.readouterr().err


EVAL_CLI = """
eval_sets:
  - {name: hep, hf_id: evalplus/humanevalplus, split: test, license: mit, format: instruction,
     fields: {instruction: prompt, response: canonical_solution}}
sandbox: {backend: local}
eval:
  engine: hf
  max_tokens: 8
  loss_max_rows: 2
  gate: {min_problems: 2}
  benchmarks:
    - {name: hep, hf_id: evalplus/humanevalplus, split: test, license: mit, format: benchmark,
       fields: {prompt: prompt, tests: test, entry_point: entry_point, reference: canonical_solution}}
"""


def test_eval_cli_tiny_exit_code(make_config, write_rows, tiny_adapter, monkeypatch, capsys):
    from finetune.data import sources

    from .conftest import row
    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    he = [{"prompt": f"def f{i}():\n    \"\"\"doc\"\"\"\n", "entry_point": f"f{i}",
           "test": f"def check(candidate):\n    assert candidate() == {i}\n", "canonical_solution": f"    return {i}\n"}
          for i in range(2)]
    monkeypatch.setattr(sources, "hf_loader", lambda spec, subset, split: he)
    write_rows("data/val.jsonl", [dict(row(i), language="python") for i in range(2)])
    code = main(["eval", "--config", str(make_config(EVAL_CLI))])
    out = capsys.readouterr().out
    assert code in (0, 3)
    assert (tiny_adapter.parents[1] / "eval" / "gate.json").exists()
    assert "report.md" in out and "final model: sft" in out


def test_eval_cli_without_adapter_exits_1(make_config, capsys):
    assert main(["eval", "--config", str(make_config("eval: {engine: hf, benchmarks: []}"))]) == 1
    assert "run the sft stage first" in capsys.readouterr().err


def test_eval_cli_without_docker_exits_1(make_config, tiny_adapter, monkeypatch, capsys):
    from finetune.sandbox import backend
    monkeypatch.setattr(backend, "docker_available", lambda: "no docker")
    assert main(["eval", "--config", str(make_config("sandbox: {backend: docker}\neval: {engine: hf, benchmarks: []}"))]) == 1
    assert "docker is not available: no docker" in capsys.readouterr().err


def test_export_cli_gate_failed_exits_3(make_config, capsys):
    from finetune.config import load_config

    from .test_export_gate import adapter, write_gate
    path = make_config()
    cfg = load_config(path)
    adapter(cfg)
    write_gate(cfg, passed=False, reasons=["he/python: dropped 5.0 points"])
    assert main(["export", "--config", str(path)]) == 3
    err = capsys.readouterr().err
    assert "release gate failed: he/python" in err and "eval/report.md" in err


def test_export_cli_without_llama_cpp_exits_1(make_config, monkeypatch, capsys):
    pytest.importorskip("peft")
    from finetune.config import load_config

    from .test_export_gate import write_gate
    from .test_export_stage import tiny_adapter
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    path = make_config()
    cfg = load_config(path)
    tiny_adapter(cfg)
    write_gate(cfg)
    assert main(["export", "--config", str(path)]) == 1
    assert "LLAMA_CPP_DIR" in capsys.readouterr().err
