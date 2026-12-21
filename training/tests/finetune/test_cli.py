import pytest

from finetune.__main__ import main

TINY = "finetune/configs/tiny.yaml"


def test_unimplemented_stage_exits_2(capsys):
    assert main(["sft", "--config", TINY]) == 2
    assert "stage 'sft' is not implemented yet" in capsys.readouterr().err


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
