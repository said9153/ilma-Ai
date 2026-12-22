"""spec 5.8-এর "ছোট পুরো রান": data থেকে eval পর্যন্ত সব ধাপ, CPU-তে ছোট random মডেল দিয়ে।

random মডেল কখনো ঠিক উত্তর লেখে না, তাই problems আর sample-এর উত্তর স্ক্রিপ্ট করা; বাকি সব আসল:
SFT/DPO training, local sandbox-এ কোড চালানো, eval-এর loss আর tiny মডেলের উত্তর।
"""

import re
import textwrap

import pytest

pytest.importorskip("trl")

from finetune.config import load_config  # noqa: E402

CONFIG = """
name: full
base_model: tiny-random
work_dir: {work}
system_prompt: You are Ilma.
datasets:
  - {{name: fake, hf_id: fake/fake, split: train, license: mit, format: instruction, fields: {{instruction: q, response: a}}}}
eval_sets:
  - {{name: he, hf_id: fake/he, split: test, license: mit, format: instruction,
     fields: {{instruction: prompt, response: canonical_solution}}}}
mix: {{cap_share: 0.5, min_examples: 3, max_repeat: 2, val_fraction: 0.2}}
sft: {{lora_r: 4, lora_alpha: 8, batch_size: 2, grad_accum: 1, max_length: 256, max_steps: 2,
       eval_steps: 2, save_steps: 2, logging_steps: 1, bf16: false}}
sandbox: {{backend: local, timeout_s: 20, workers: 2}}
problems:
  model: tiny-random
  engine: hf
  languages: []
  sets:
    - {{name: ps, hf_id: fake/ps, split: train, license: mit, format: problem, fields: {{prompt: q, tests: t, reference: r}}}}
sample: {{engine: hf, n: 2, max_tokens: 16}}
dpo: {{max_steps: 1, bf16: false, batch_size: 1, grad_accum: 1, max_length: 256, val_fraction: 0}}
export: {{create: false}}
eval:
  engine: hf
  max_tokens: 16
  loss_max_rows: 4
  gate: {{min_problems: 1, min_loss_rows: 1}}
  benchmarks:
    - {{name: he, hf_id: fake/he, split: test, license: mit, format: benchmark,
       fields: {{prompt: prompt, tests: test, entry_point: entry_point, reference: canonical_solution}}}}
"""

TRAIN = [{"q": f"Write helper number {i} for {topic}",
          "a": f"Here is a careful {topic} helper with clear names.\n```python\ndef {topic}_{i}(x):\n    return x + {i}\n```"}
         for i, topic in enumerate(["sorting", "hashing", "parsing", "caching", "logging", "retries", "paging", "queues"])]
PS = [{"q": f"Write a python function f{i}.", "t": f"assert f{i}() == {i}", "r": f"def f{i}(): return {i}"} for i in range(3)]
HE = [{"prompt": f"def g{i}():\n    \"\"\"Return {i}.\"\"\"\n", "entry_point": f"g{i}",
       "test": f"def check(candidate):\n    assert candidate() == {i}\n", "canonical_solution": f"    return {i}\n"}
      for i in range(2)]


def loader(spec, subset=None, split=None):
    return {"fake": TRAIN, "ps": PS, "he": HE}[spec.name]


def sample_answers(conversations, n):
    """প্রতিটা প্রশ্নে একটা ঠিক আর একটা ভুল Python উত্তর, যাতে DPO জোড়া পায়।"""
    out = []
    for conv in conversations:
        i = int(re.search(r"function f(\d+)", conv[-1]["content"]).group(1))
        right, wrong = f"```python\ndef f{i}():\n    return {i}\n```", f"```python\ndef f{i}():\n    return -1\n```"
        out.append([right, wrong] + [wrong] * (n - 2))
    return out


def test_tiny_full_run(tmp_path, monkeypatch):
    from finetune.data.pipeline import run_data
    from finetune.dpo.train import run_dpo
    from finetune.eval.stage import eval_adapters, run_eval
    from finetune.execute.stage import make_backend, run_execute
    from finetune.generate import hf_chat
    from finetune.problems.stage import run_problems
    from finetune.sample.stage import run_sample
    from finetune.sft.train import run_sft

    monkeypatch.setenv("ILMA_UNSAFE_LOCAL_SANDBOX", "1")
    path = tmp_path / "full.yaml"
    path.write_text(textwrap.dedent(CONFIG.format(work=tmp_path / "work")), encoding="utf-8")
    cfg = load_config(path)
    work = cfg.work_dir
    backend = make_backend(cfg)

    run_data(cfg, loader=loader, fetch_license=lambda hf_id: "mit")
    assert (work / "data" / "sft.jsonl").exists() and (work / "data" / "val.jsonl").exists()
    run_sft(cfg)
    assert (work / "sft" / "adapter" / "adapter_config.json").exists()

    run_problems(cfg, loader, lambda hf_id: "mit", backend, lambda convs, n: [[None] * n for _ in convs])
    assert (work / "problems" / "problems.jsonl").exists()
    run_sample(cfg, sample_answers)
    assert (work / "sample" / "samples.jsonl").exists()
    run_execute(cfg, backend)
    assert (work / "execute" / "report.md").exists()
    run_dpo(cfg)
    assert (work / "dpo" / "adapter" / "adapter_config.json").exists()

    gens = {name: hf_chat(cfg.base_model, adapter=p, temperature=0.0, top_p=1.0, max_tokens=cfg.eval.max_tokens,
                          seed=cfg.eval.seed) for name, p in eval_adapters(cfg).items()}
    result = run_eval(cfg, loader, backend, gens)
    assert result.final_model == "dpo"
    assert (work / "eval" / "gate.json").exists() and (work / "eval" / "loss.json").exists()
    md = (work / "eval" / "report.md").read_text()
    assert "| row | base | sft | dpo |" in md

    # export gate মানে: random মডেলে gate সাধারণত fail, তখন কোনো GGUF হয় না
    from finetune.export.gate import GateError
    from finetune.export.stage import run_export

    from .test_export_build import FakeRun, fake_llama
    monkeypatch.setenv("LLAMA_CPP_DIR", str(fake_llama(tmp_path)))
    if result.passed:
        assert run_export(cfg, FakeRun()).gguf.exists()
    else:
        with pytest.raises(GateError):
            run_export(cfg, FakeRun())
        assert not list(work.glob("export/*.gguf"))
