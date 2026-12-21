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
