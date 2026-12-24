"""Kaggle আর Colab notebook ও তাদের config: কোড ঠিক আছে, ভাগগুলো সব ধাপ ক্রমে ঢাকে, token ছাপা হয় না।"""

import ast
import json
from pathlib import Path

import pytest

from finetune.__main__ import STAGES
from finetune.config import load_config

TRAINING = Path(__file__).resolve().parents[2]
NOTEBOOKS = {"kaggle": TRAINING / "finetune" / "kaggle" / "ilma_kaggle.ipynb",
             "colab": TRAINING / "finetune" / "colab" / "ilma_colab.ipynb"}
KAGGLE_LANGS = {"python", "javascript", "java", "c", "c++", "go", "ruby", "php", "perl", "shell"}
MULTIPLE = {"cpp": "c++", "go": "go", "java": "java", "js": "javascript", "php": "php", "pl": "perl",
            "rb": "ruby", "sh": "shell"}


def code_cells(platform):
    nb = json.loads(NOTEBOOKS[platform].read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_notebook_cells_are_valid_python(platform):
    cells = code_cells(platform)
    assert len(cells) >= 6
    for src in cells:
        compile(src, "cell", "exec")


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_parts_cover_every_stage_in_order(platform):
    tree = ast.parse("\n".join(code_cells(platform)))
    parts = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PARTS")
    covered = []
    for k in sorted(parts):
        first, last = parts[k]
        covered += STAGES[STAGES.index(first):STAGES.index(last) + 1]
    assert covered == list(STAGES)


@pytest.mark.parametrize("platform", NOTEBOOKS)
def test_notebook_runs_its_config_without_printing_token(platform):
    src = "\n".join(code_cells(platform))
    assert f'CONFIG = "finetune/configs/{platform}.yaml"' in src and "ILMA_UNSAFE_LOCAL_SANDBOX" in src
    assert "SKIP_IMAGES" in src and "run_all.sh" in src
    for line in src.splitlines():
        if "print(" in line:
            assert "environ" not in line and "get_secret" not in line, line


@pytest.mark.parametrize("platform,work,gpus", [("kaggle", "/kaggle/working/", 2), ("colab", "/content/drive/", 1)])
def test_config_fits_free_gpu(platform, work, gpus):
    cfg = load_config(TRAINING / "finetune" / "configs" / f"{platform}.yaml")
    assert cfg.sft.fp16 and not cfg.sft.bf16 and cfg.dpo.fp16 and not cfg.dpo.bf16
    assert cfg.sandbox.backend == "local" and str(cfg.work_dir).startswith(work)
    assert "32B" not in cfg.bangla.model and "32B" not in cfg.problems.model
    assert cfg.bangla.tensor_parallel_size <= gpus and cfg.problems.tensor_parallel_size <= gpus
    assert cfg.eval.tensor_parallel_size <= gpus and cfg.sample.tensor_parallel_size <= gpus
    if gpus == 1:  # একটা ১৬ GB T4-এ 7B শুধু ৪-bit-এ আঁটে
        assert cfg.bangla.model.endswith("-AWQ") and cfg.problems.model.endswith("-AWQ")

    assert all(d.max_rows for d in cfg.datasets)
    assert set(cfg.problems.languages) <= KAGGLE_LANGS
    for bench in cfg.eval.benchmarks:
        for sub in bench.subsets:
            assert MULTIPLE[sub.split("-", 1)[1]] in KAGGLE_LANGS, sub
    assert cfg.export.create is False


def test_colab_skips_finished_stages_after_a_disconnect():
    src = "\n".join(code_cells("colab"))
    assert "colab_done.txt" in src and "drive.mount" in src and 'userdata.get("HF_TOKEN")' in src


def test_laptop_config_fits_a_cpu():
    cfg = load_config(TRAINING / "finetune" / "configs" / "laptop.yaml")
    assert "0.5B" in cfg.base_model and not cfg.sft.bf16 and not cfg.sft.fp16
    assert sum(d.max_rows for d in cfg.datasets) <= 3000 and cfg.sft.max_length <= 1024
    assert cfg.eval.engine == "hf" and cfg.eval.models == ["base", "sft"] and cfg.eval.bangla_set is None
    assert all(not b.subsets for b in cfg.eval.benchmarks) and cfg.eval.max_problems
    assert cfg.export.quant == "Q8_0" and cfg.export.model_name == "ilma-laptop:0.1"


def test_kaggle_writes_bengali_banglish_and_hindi():
    cfg = load_config(TRAINING / "finetune" / "configs" / "kaggle.yaml")
    assert set(cfg.bangla.languages) == {"bn", "banglish", "hi"}
    assert cfg.bangla.languages["banglish"] >= cfg.bangla.languages["hi"]
    assert "same language and script" in cfg.system_prompt and "Banglish" in cfg.system_prompt


def test_kaggle_has_four_parts_with_language_rewrite_alone_in_part_one():
    tree = ast.parse("\n".join(code_cells("kaggle")))
    parts = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PARTS")
    assert parts == {1: ("data", "bangla"), 2: ("sft", "sft"), 3: ("problems", "dpo"), 4: ("eval", "export")}
    src = "\n".join(code_cells("kaggle"))
    assert "PART == 4" in src and "VPS" not in src
