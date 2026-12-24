import json

import pytest

from finetune.config import load_config
from finetune.eval.bench import BenchProblem
from finetune.eval.passk import RowScore, check_references, row_key, run_pass_at_1
from finetune.sandbox.backend import RunResult


def prob(i, lang="python", bench="he", ref=None):
    return BenchProblem(id=f"{bench}:{i}", bench=bench, language=lang, prompt=f"def f{i}():\n    \"\"\"doc\"\"\"\n",
                        tests=f"assert f{i}() == {i}", entry_point=f"f{i}", reference=ref, stop_tokens=[])


class Gen:
    """প্রতিটা প্রশ্নে স্ক্রিপ্ট করা উত্তর: id-র শেষ সংখ্যা জোড় হলে ঠিক (RIGHT), বিজোড় হলে ভুল।"""

    def __init__(self, raise_on_call=None, none_for=()):
        self.calls, self.seen = 0, []
        self.raise_on_call, self.none_for = raise_on_call, set(none_for)

    def __call__(self, conversations, n):
        self.calls += 1
        if self.raise_on_call == self.calls:
            raise RuntimeError("gpu died")
        out = []
        for conv in conversations:
            text = conv[-1]["content"]
            i = int(text.split("def f")[1].split("(")[0])
            self.seen.append(i)
            body = "RIGHT" if i % 2 == 0 else "WRONG"
            out.append([None if i in self.none_for else f"```python\ndef f{i}():\n    return '{body}'\n```"])
        return out


class Backend:
    def __init__(self, error_when=None):
        self.runs, self.error_when = [], error_when

    def run(self, runner, files):
        text = "\n".join(files.values())
        self.runs.append(text)
        if self.error_when and self.error_when(text):
            return RunResult("error", 125, "", "docker", 0.01)
        ok = "RIGHT" in text or "return" in text and "WRONG" not in text and "BADREF" not in text
        return RunResult("pass", 0, text, "", 0.01) if ok else RunResult("fail", 1, "", "", 0.01)


@pytest.fixture
def cfg(make_config):
    return load_config(make_config("eval: {chunk_size: 2, gate: {min_problems: 2}}"))


def test_pass_at_1_scores_rows(cfg):
    probs = [prob(i) for i in range(4)] + [prob(i, bench="mb") for i in range(2)]
    scores = run_pass_at_1(cfg, probs, Gen(), "sft", Backend())
    assert scores["he/python"] == RowScore(passed=2, total=4, measured=True)
    assert scores["he/python"].score == 50.0
    assert scores["mb/python"].passed == 1
    rows = [json.loads(x) for x in (cfg.work_dir / "eval" / "sft" / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {r["row"] for r in rows} == {"he/python", "mb/python"}


def test_row_key():
    assert row_key(prob(0, lang="c++", bench="mpe:humaneval-cpp")) == "mpe:humaneval-cpp/c++"


def test_unsupported_language_not_measured(cfg):
    gen = Gen()
    scores = run_pass_at_1(cfg, [prob(i, lang="lua", bench="lu") for i in range(3)], gen, "base", Backend())
    assert scores["lu/lua"] == RowScore(passed=0, total=3, measured=False)
    assert gen.calls == 0


def test_small_row_not_measured(cfg):
    gen = Gen()
    scores = run_pass_at_1(cfg, [prob(0, bench="tiny")], gen, "base", Backend())
    assert scores["tiny/python"].measured is False and gen.calls == 0


def test_pass_at_1_resumes(cfg):
    probs = [prob(i) for i in range(6)]
    with pytest.raises(RuntimeError, match="gpu died"):
        run_pass_at_1(cfg, probs, Gen(raise_on_call=2), "dpo", Backend())
    gen, backend = Gen(), Backend()
    scores = run_pass_at_1(cfg, probs, gen, "dpo", backend)
    assert sorted(gen.seen) == [2, 3, 4, 5]  # প্রথম chunk আগেই লেখা
    assert scores["he/python"].passed == 3 and scores["he/python"].total == 6
    again = Backend()
    run_pass_at_1(cfg, probs, Gen(), "dpo", again)
    assert again.runs == []


def test_sandbox_error_retried(cfg):
    probs = [prob(i) for i in range(4)]
    with pytest.raises(RuntimeError, match="sandbox"):
        run_pass_at_1(cfg, probs, Gen(), "sft", Backend(error_when=lambda t: True))
    results = cfg.work_dir / "eval" / "sft" / "results.jsonl"
    assert not results.exists() or results.read_text() == ""
    assert run_pass_at_1(cfg, probs, Gen(), "sft", Backend())["he/python"].passed == 2


def test_one_sandbox_error_stops_before_scoring(cfg):
    probs = [prob(i) for i in range(4)]
    with pytest.raises(RuntimeError, match="again"):
        run_pass_at_1(cfg, probs, Gen(), "sft", Backend(error_when=lambda t: "def f2()" in t and "RIGHT" in t))
    assert run_pass_at_1(cfg, probs, Gen(), "sft", Backend())["he/python"].passed == 2


def test_truncated_reply_counts_as_fail(cfg):
    scores = run_pass_at_1(cfg, [prob(i) for i in range(2)], Gen(none_for={0}), "base", Backend())
    assert scores["he/python"] == RowScore(passed=0, total=2, measured=True)


def test_reference_check_passes(cfg):
    probs = [prob(i, ref=f"    return {i}\n") for i in range(3)] + [prob(9)]
    rates = check_references(cfg, probs, Backend())
    assert rates == {"he/python": 1.0}


def test_reference_check_aborts(cfg):
    probs = [prob(i, ref="    return 0  # BADREF\n") for i in range(3)]
    with pytest.raises(RuntimeError, match="harness or an image is broken"):
        check_references(cfg, probs, Backend())


def test_reference_check_sandbox_error(cfg):
    with pytest.raises(RuntimeError, match="sandbox"):
        check_references(cfg, [prob(0, ref="    return 0\n")], Backend(error_when=lambda t: True))


def test_vllm_multi_uses_one_llm_and_a_lora_per_model(monkeypatch, tmp_path):
    import sys
    import types

    made, calls = [], []

    class Out:
        def __init__(self, text):
            self.outputs = [types.SimpleNamespace(text=text, finish_reason="stop")]

    class Tok:
        def apply_chat_template(self, conv, add_generation_prompt, tokenize):
            return list(range(len(conv[-1]["content"])))

    class LLM:
        def __init__(self, **kw):
            made.append(kw)

        def get_tokenizer(self):
            return Tok()

        def chat(self, convs, params, lora_request=None):
            calls.append((len(convs), params, lora_request))
            return [Out("ok") for _ in convs]

    class SamplingParams:
        def __init__(self, **kw):
            self.kw = kw

    class LoRARequest:
        def __init__(self, name, idx, path):
            self.name, self.idx, self.path = name, idx, path

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = LLM, SamplingParams
    lora = types.ModuleType("vllm.lora.request")
    lora.LoRARequest = LoRARequest
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", lora)

    from finetune.generate import vllm_multi
    gens = vllm_multi("m", adapters={"base": None, "sft": tmp_path / "a", "dpo": tmp_path / "b"}, lora_rank=16,
                      max_tokens=10, tensor_parallel_size=1, max_model_len=100, gpu_memory_utilization=0.9, seed=1)
    assert len(made) == 1 and made[0]["enable_lora"] is True and made[0]["max_lora_rank"] == 16
    long = [{"role": "user", "content": "x" * 95}]
    short = [{"role": "user", "content": "hi"}]
    assert gens["base"]([short, long], 1) == [["ok"], [None]]
    assert gens["sft"]([short], 1) == [["ok"]]
    gens["dpo"]([short], 1)
    loras = [c[2] for c in calls]
    assert loras[0] is None and loras[1].path == str(tmp_path / "a") and loras[2].path == str(tmp_path / "b")
    assert loras[1].idx != loras[2].idx
    assert calls[0][1].kw["temperature"] == 0 and calls[0][1].kw["n"] == 1


def test_answers_redone_when_problem_changes(cfg):
    probs = [prob(i) for i in range(2)]
    run_pass_at_1(cfg, probs, Gen(), "sft", Backend())
    changed = [BenchProblem(**{**p.__dict__, "tests": p.tests + "\nassert True"}) for p in probs]
    gen = Gen()
    run_pass_at_1(cfg, changed, gen, "sft", Backend())
    assert sorted(gen.seen) == [0, 1]  # prompt/test বদলালে পুরনো উত্তর আর ফল চলে না
