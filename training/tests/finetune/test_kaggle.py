"""Kaggle notebook আর kaggle.yaml: notebook-এর কোড ঠিক আছে, ভাগগুলো সব ধাপ ক্রমে ঢাকে, token ছাপা হয় না।"""

import ast
import json
from pathlib import Path

from finetune.__main__ import STAGES
from finetune.config import load_config

TRAINING = Path(__file__).resolve().parents[2]
NOTEBOOK = TRAINING / "finetune" / "kaggle" / "ilma_kaggle.ipynb"
KAGGLE_LANGS = {"python", "javascript", "java", "c", "c++", "go", "ruby", "php", "perl", "shell"}
MULTIPLE = {"cpp": "c++", "go": "go", "java": "java", "js": "javascript", "php": "php", "pl": "perl",
            "rb": "ruby", "sh": "shell"}


def code_cells():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_cells_are_valid_python():
    cells = code_cells()
    assert len(cells) >= 6
    for src in cells:
        compile(src, "cell", "exec")


def test_parts_cover_every_stage_in_order():
    tree = ast.parse("\n".join(code_cells()))
    parts = next(ast.literal_eval(n.value) for n in ast.walk(tree)
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PARTS")
    covered = []
    for k in sorted(parts):
        first, last = parts[k]
        covered += STAGES[STAGES.index(first):STAGES.index(last) + 1]
    assert covered == list(STAGES)


def test_notebook_runs_kaggle_config_without_printing_token():
    src = "\n".join(code_cells())
    assert 'CONFIG = "finetune/configs/kaggle.yaml"' in src and "ILMA_UNSAFE_LOCAL_SANDBOX" in src
    assert "SKIP_IMAGES" in src and "run_all.sh" in src
    for line in src.splitlines():
        if "print(" in line:
            assert "environ" not in line and "get_secret" not in line, line


def test_kaggle_config_fits_kaggle():
    cfg = load_config(TRAINING / "finetune" / "configs" / "kaggle.yaml")
    assert cfg.sft.fp16 and not cfg.sft.bf16 and cfg.dpo.fp16 and not cfg.dpo.bf16
    assert cfg.sandbox.backend == "local" and str(cfg.work_dir).startswith("/kaggle/working/")
    assert "32B" not in cfg.bangla.model and "32B" not in cfg.problems.model
    assert cfg.bangla.tensor_parallel_size <= 2 and cfg.problems.tensor_parallel_size <= 2
    assert all(d.max_rows for d in cfg.datasets)
    assert set(cfg.problems.languages) <= KAGGLE_LANGS
    for bench in cfg.eval.benchmarks:
        for sub in bench.subsets:
            assert MULTIPLE[sub.split("-", 1)[1]] in KAGGLE_LANGS, sub
    assert cfg.export.create is False
