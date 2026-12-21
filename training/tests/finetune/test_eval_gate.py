import json

import pytest

from finetune.config import GateConfig, load_config
from finetune.data.pipeline import EmptyStageError
from finetune.eval import gate, stage
from finetune.eval.passk import RowScore

G = GateConfig()


def rs(score, total=100, measured=True):
    return RowScore(passed=round(score * total / 100), total=total, measured=measured)


def scores(base: dict, final: dict, final_name="dpo"):
    return {"base": {k: rs(v) for k, v in base.items()}, final_name: {k: rs(v) for k, v in final.items()}}


def test_gate_passes_when_better_everywhere():
    r = gate.decide(scores({"he/python": 50, "bangla": 40}, {"he/python": 60, "bangla": 55}), {}, G, "dpo")
    assert r.passed and r.final_model == "dpo"
    assert r.base_avg == pytest.approx(45.0) and r.final_avg == pytest.approx(57.5)
    assert r.reasons == []


def test_gate_fails_on_one_language_drop():
    r = gate.decide(scores({"he/python": 50, "mpe:humaneval-rs/rust": 40},
                           {"he/python": 70, "mpe:humaneval-rs/rust": 37}), {}, G, "dpo")
    assert r.final_avg > r.base_avg
    assert not r.passed
    assert any("mpe:humaneval-rs/rust" in x and "3.0" in x for x in r.reasons)


def test_gate_fails_without_average_gain():
    r = gate.decide(scores({"he/python": 50, "bangla": 40}, {"he/python": 51, "bangla": 39}), {}, G, "dpo")
    assert not r.passed
    assert any("average" in x for x in r.reasons)


def test_gate_fails_on_loss_increase():
    s = scores({"he/python": 50}, {"he/python": 60})
    losses = {"base": {"python": (1.0, 50), "go": (1.0, 5)}, "dpo": {"python": (1.10, 50), "go": (2.0, 5)}}
    r = gate.decide(s, losses, G, "dpo")
    assert not r.passed
    assert any("python" in x and "loss" in x for x in r.reasons)
    assert not any("go" in x for x in r.reasons)  # ২০-এর কম সারি: গোনা হয় না
    ok = gate.decide(s, {"base": {"python": (1.0, 50)}, "dpo": {"python": (1.04, 50)}}, G, "dpo")
    assert ok.passed


def test_unmeasured_rows_ignored():
    s = scores({"he/python": 50}, {"he/python": 60})
    s["base"]["mpe:humaneval-lua/lua"] = rs(80, measured=False)
    s["dpo"]["mpe:humaneval-lua/lua"] = rs(0, measured=False)
    s["dpo"]["only/final"] = rs(0)  # base-এ মাপা হয়নি
    r = gate.decide(s, {}, G, "dpo")
    assert r.passed and r.final_avg == pytest.approx(60.0)


def test_nothing_measured_fails():
    s = {"base": {"bangla": RowScore(0, 0, False)}, "sft": {"bangla": RowScore(0, 0, False)}}
    r = gate.decide(s, {}, G, "sft")
    assert not r.passed and r.reasons == ["nothing measured"]
    assert not gate.decide({"sft": {"he/python": rs(50)}}, {}, G, "sft").passed  # base নেই


def test_report_files_written(make_config):
    cfg = load_config(make_config("eval: {benchmarks: []}"))
    s = scores({"he/python": 50, "bangla": 40}, {"he/python": 60, "bangla": 55})
    s["sft"] = {"he/python": rs(55), "bangla": rs(45)}
    s["base"]["mpe:humaneval-lua/lua"] = rs(0, total=3, measured=False)
    losses = {"base": {"python": (1.0, 50)}, "dpo": {"python": (0.9, 50)}}
    result = gate.decide(s, losses, G, "dpo")
    gate.write_report(cfg, s, losses, result, {"bangla": {"dpo": {"bangla_ok": 90, "tests_ok": 30, "tests_total": 40}}})
    assert gate.read_gate(cfg) == result
    saved = json.loads((cfg.work_dir / "eval" / "scores.json").read_text())
    assert saved["dpo"]["he/python"]["passed"] == 60
    md = (cfg.work_dir / "eval" / "report.md").read_text()
    assert md.index("PASSED") < md.index("he/python")
    for text in ("he/python", "bangla", "mpe:humaneval-lua/lua", "+10.0", "0.9000", "tests_ok"):
        assert text in md


def test_read_gate_missing(make_config):
    assert gate.read_gate(load_config(make_config("eval: {benchmarks: []}"))) is None


class _Gen:
    def __init__(self):
        self.calls = 0

    def __call__(self, conversations, n):
        self.calls += 1
        return [[None] for _ in conversations]


@pytest.fixture
def eval_cfg(make_config, monkeypatch):
    monkeypatch.setattr(stage, "language_losses", lambda cfg, adapters: {m: {} for m in ["base", *adapters]})
    return load_config(make_config("eval: {benchmarks: [], bangla_set: null}"))


def _adapter(cfg, name):
    path = cfg.work_dir / name / "adapter"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text("{}")


def test_eval_skips_missing_dpo(eval_cfg):
    _adapter(eval_cfg, "sft")
    assert stage.eval_adapters(eval_cfg) == {"base": None, "sft": eval_cfg.work_dir / "sft" / "adapter"}
    gens = {"base": _Gen(), "sft": _Gen()}
    result = stage.run_eval(eval_cfg, lambda *a: [], None, gens)
    assert result.final_model == "sft"
    assert not result.passed and result.reasons == ["nothing measured"]
    assert gate.read_gate(eval_cfg) == result


def test_eval_requires_an_adapter(eval_cfg):
    with pytest.raises(EmptyStageError, match="run the sft stage first"):
        stage.run_eval(eval_cfg, lambda *a: [], None, {"base": _Gen()})
