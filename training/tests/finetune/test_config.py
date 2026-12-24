import textwrap

import pytest

from finetune.config import ConfigError, load_config

BASE = """
name: t
base_model: Qwen/x
work_dir: run
system_prompt: hi
datasets:
  - {name: a, hf_id: o/a, split: train, license: mit, format: %s}
eval_sets: []
%s
"""


def write(tmp_path, fmt="instruction", extra=""):
    p = tmp_path / "c.yaml"
    p.write_text(textwrap.dedent(BASE % (fmt, extra)), encoding="utf-8")
    return p


def test_load_tiny_config():
    cfg = load_config("finetune/configs/tiny.yaml")
    assert cfg.name == "tiny"
    assert len(cfg.datasets) >= 1
    assert cfg.mix.cap_share == 0.5
    assert cfg.work_dir.is_absolute()


def test_defaults_applied(tmp_path):
    cfg = load_config(write(tmp_path))
    assert cfg.clean.minhash_threshold == 0.85
    assert cfg.clean.contamination_ngram == 13
    assert cfg.work_dir == (tmp_path / "run").resolve()


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ConfigError, match="format"):
        load_config(write(tmp_path, fmt="csv"))


def test_bad_share_rejected(tmp_path):
    with pytest.raises(ConfigError, match="cap_share"):
        load_config(write(tmp_path, extra="mix: {cap_share: 1.5}"))


def test_missing_required_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nwork_dir: r\nsystem_prompt: s\ndatasets: []\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="base_model"):
        load_config(p)


def test_fields_must_be_mapping(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: t\nbase_model: b\nwork_dir: r\nsystem_prompt: s\ndatasets:\n"
                 "  - {name: a, hf_id: o/a, split: train, license: mit, format: instruction, fields: q}\n",
                 encoding="utf-8")
    with pytest.raises(ConfigError, match="fields"):
        load_config(p)


def test_sft_and_bangla_default_when_missing(tmp_path):
    from finetune.config import BanglaConfig, TrainConfig
    cfg = load_config(write(tmp_path))
    assert cfg.sft == TrainConfig()
    assert cfg.bangla == BanglaConfig()
    assert cfg.sft.lora_r == 16 and cfg.sft.learning_rate == 2e-4 and cfg.sft.max_length == 4096
    assert cfg.bangla.share == 0.05 and cfg.bangla.model == "Qwen/Qwen2.5-Coder-32B-Instruct"


def test_sft_values_read_from_yaml(tmp_path):
    from finetune.config import TrainConfig
    cfg = load_config(write(tmp_path, extra="sft: {lora_r: 8, quantize_4bit: true, max_steps: 3}"))
    assert cfg.sft.lora_r == 8
    assert cfg.sft.quantize_4bit is True
    assert cfg.sft.max_steps == 3
    assert cfg.sft.lora_alpha == TrainConfig().lora_alpha


def test_sft_unknown_key_rejected(tmp_path):
    with pytest.raises(ConfigError, match=r"sft: unknown keys \['lr'\]"):
        load_config(write(tmp_path, extra="sft: {lr: 1}"))


@pytest.mark.parametrize("key,value", [
    ("lora_r", 0), ("learning_rate", 0), ("epochs", 0), ("batch_size", 0), ("max_length", 16),
])
def test_sft_invalid_values_rejected(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"sft.{key}"):
        load_config(write(tmp_path, extra=f"sft: {{{key}: {value}}}"))


def test_bangla_share_range(tmp_path):
    with pytest.raises(ConfigError, match="bangla.share"):
        load_config(write(tmp_path, extra="bangla: {share: 1.5}"))
    with pytest.raises(ConfigError, match="bangla.min_bangla_ratio"):
        load_config(write(tmp_path, extra="bangla: {min_bangla_ratio: -0.1}"))
    assert load_config(write(tmp_path, extra="bangla: {share: 0}")).bangla.share == 0


def test_sandbox_defaults(tmp_path):
    from finetune.config import SandboxConfig
    cfg = load_config(write(tmp_path))
    assert cfg.sandbox == SandboxConfig()
    assert cfg.sandbox.timeout_s == 10 and cfg.sandbox.backend == "docker"


@pytest.mark.parametrize("key,value", [
    ("backend", "podman"), ("timeout_s", 0), ("memory_mb", 32), ("workers", 0), ("output_chars", -1),
])
def test_sandbox_rejects_bad_values(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"sandbox.{key}"):
        load_config(write(tmp_path, extra=f"sandbox: {{{key}: {value}}}"))


def test_config_problems_defaults(tmp_path):
    cfg = load_config(write(tmp_path))
    p = cfg.problems
    assert p.sets == [] and p.engine == "vllm" and p.per_language == 2000
    assert len(p.languages) == 16 and "python" not in p.languages
    assert "c++" in p.languages and "c#" in p.languages


def test_config_problems_languages_canonical(tmp_path):
    cfg = load_config(write(tmp_path, extra="problems: {languages: [cpp, csharp, bash, golang]}"))
    assert cfg.problems.languages == ["c++", "c#", "shell", "go"]


def test_config_rejects_unknown_language(tmp_path):
    with pytest.raises(ConfigError, match="problems.languages"):
        load_config(write(tmp_path, extra="problems: {languages: [kotlin]}"))


def test_problem_set_must_be_problem_format(tmp_path):
    bad = "problems: {sets: [{name: p, hf_id: o/p, split: train, license: mit, format: instruction}]}"
    with pytest.raises(ConfigError, match="format: problem"):
        load_config(write(tmp_path, extra=bad))
    good = "problems: {sets: [{name: p, hf_id: o/p, split: train, license: mit, format: problem}]}"
    assert load_config(write(tmp_path, extra=good)).problems.sets[0].format == "problem"


@pytest.mark.parametrize("key,value", [("engine", "tgi"), ("per_language", 0), ("chunk_size", 0), ("max_tokens", 0)])
def test_problems_rejects_bad_values(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"problems.{key}"):
        load_config(write(tmp_path, extra=f"problems: {{{key}: {value}}}"))


def test_config_sample_defaults(tmp_path):
    s = load_config(write(tmp_path)).sample
    assert (s.n, s.temperature, s.max_tokens, s.engine, s.adapter) == (8, 0.8, 1024, "vllm", None)


@pytest.mark.parametrize("key,value", [("n", 1), ("engine", "tgi"), ("max_tokens", 0), ("chunk_size", 0),
                                       ("top_p", 0), ("temperature", -1), ("max_problems", 0)])
def test_config_sample_rejects_bad_values(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"sample.{key}"):
        load_config(write(tmp_path, extra=f"sample: {{{key}: {value}}}"))


def test_config_dpo_defaults(tmp_path):
    d = load_config(write(tmp_path)).dpo
    assert (d.pairs_per_problem, d.beta, d.learning_rate, d.val_fraction, d.bf16) == (2, 0.1, 5e-6, 0.05, True)


@pytest.mark.parametrize("key,value", [("pairs_per_problem", 0), ("beta", 0), ("learning_rate", 0),
                                       ("val_fraction", 1), ("max_length", 32), ("batch_size", 0)])
def test_config_dpo_rejects_bad_values(tmp_path, key, value):
    with pytest.raises(ConfigError, match=f"dpo.{key}"):
        load_config(write(tmp_path, extra=f"dpo: {{{key}: {value}}}"))


EVAL = """
eval_sets:
  - {name: he, hf_id: o/he, split: test, license: mit, format: instruction, fields: {instruction: p, response: s}}
eval:
  benchmarks:
    - {name: he, hf_id: %s, split: test, license: mit, format: benchmark, fields: {prompt: p, tests: t}}
  %s
"""


def test_eval_config_defaults_and_gate(tmp_path):
    cfg = load_config(write(tmp_path, extra=EVAL % ("o/he", "gate: {max_drop_points: 3}")))
    e = cfg.eval
    assert e.gate.max_drop_points == 3 and e.gate.min_avg_gain == 0.0 and e.gate.reference_min_pass == 0.95
    assert e.models == ["base", "sft", "dpo"] and e.engine == "vllm" and len(e.benchmarks) == 1
    assert e.bangla_set is not None and e.bangla_set.name == "bangla_set.jsonl"


def test_eval_defaults_without_section(tmp_path):
    e = load_config(write(tmp_path)).eval
    assert e.benchmarks == [] and e.gate.max_drop_points == 2.0


def test_benchmark_must_be_decontaminated(tmp_path):
    with pytest.raises(ConfigError, match="eval_sets"):
        load_config(write(tmp_path, extra=EVAL % ("o/other", "")))


def test_unknown_eval_model_rejected(tmp_path):
    with pytest.raises(ConfigError, match="eval.models"):
        load_config(write(tmp_path, extra=EVAL % ("o/he", "models: [base, big]")))


@pytest.mark.parametrize("extra,match", [("engine: tpu", "eval.engine"), ("chunk_size: 0", "eval.chunk_size"),
                                         ("gate: {reference_min_pass: 0}", "reference_min_pass")])
def test_eval_rejects_bad_values(tmp_path, extra, match):
    with pytest.raises(ConfigError, match=match):
        load_config(write(tmp_path, extra=EVAL % ("o/he", extra)))


def test_export_defaults(tmp_path):
    x = load_config(write(tmp_path)).export
    assert x.quant == "Q8_0" and x.create is True and x.keep_merged is False and x.num_ctx == 4096
    assert load_config("finetune/configs/tiny.yaml").export.model_name == "ilma-tiny:1.0"
    rel = load_config(write(tmp_path, extra="export: {llama_cpp_dir: tools/llama.cpp, model_name: 'ilma-spark:1.0'}"))
    assert rel.export.llama_cpp_dir == (tmp_path / "tools" / "llama.cpp").resolve()
    assert rel.export.model_name == "ilma-spark:1.0"
    odd = write(tmp_path).read_text().replace("name: t", "name: My Run", 1)
    (tmp_path / "odd.yaml").write_text(odd)
    assert load_config(tmp_path / "odd.yaml").export.model_name == "ilma-my-run:1.0"


@pytest.mark.parametrize("extra,match", [("export: {quant: Q3}", "export.quant"),
                                         ("export: {model_name: 'Ilma Spark'}", "export.model_name"),
                                         ("export: {num_ctx: 10}", "export.num_ctx"),
                                         ("export: {temperature: 3}", "export.temperature")])
def test_export_rejects_bad_quant_and_name(tmp_path, extra, match):
    with pytest.raises(ConfigError, match=match):
        load_config(write(tmp_path, extra=extra))


def test_fp16_option_and_conflict(tmp_path):
    cfg = load_config(write(tmp_path, extra="sft: {bf16: false, fp16: true}\ndpo: {bf16: false, fp16: true}"))
    assert cfg.sft.fp16 and not cfg.sft.bf16 and cfg.dpo.fp16
    assert load_config(write(tmp_path)).sft.fp16 is False
    with pytest.raises(ConfigError, match="bf16 and .*fp16"):
        load_config(write(tmp_path, extra="sft: {bf16: true, fp16: true}"))
    with pytest.raises(ConfigError, match="bf16 and .*fp16"):
        load_config(write(tmp_path, extra="dpo: {bf16: true, fp16: true}"))


def test_bangla_languages(tmp_path):
    cfg = load_config(write(tmp_path, extra="bangla: {languages: {bn: 0.08, banglish: 0.08, hi: 0.03}}"))
    assert cfg.bangla.languages == {"bn": 0.08, "banglish": 0.08, "hi": 0.03}
    assert load_config(write(tmp_path)).bangla.languages == {}
    for bad in ("{fr: 0.1}", "{bn: 1.5}", "{bn: 0.6, hi: 0.6}", "[bn]"):
        with pytest.raises(ConfigError, match="bangla.languages"):
            load_config(write(tmp_path, extra=f"bangla: {{languages: {bad}}}"))
