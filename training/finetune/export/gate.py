"""export শুধু তখনই, যখন eval-এর gate পাস করেছে, আর সেই adapter-টাই এখনো আছে যেটা মাপা হয়েছিল।

জোর করে export করার উপায় রাখা হয়নি: দুর্বল মডেল ছাড়তে হলে config-এর eval.gate বদলে eval আবার চালান,
তাতে সিদ্ধান্তের একটা রেকর্ড থাকে।
"""

from __future__ import annotations

from pathlib import Path

from finetune.config import Config
from finetune.eval.gate import read_gate
from finetune.eval.stage import fingerprint


class GateError(Exception):
    """gate অনুমতি দেয়নি; CLI exit 3।"""


def allowed_model(cfg: Config) -> tuple[str, Path]:
    """(শেষ মডেলের নাম, adapter-এর path); gate না মানলে GateError।"""
    gate = read_gate(cfg)
    if gate is None:
        raise GateError(f"run the eval stage first: {cfg.work_dir / 'eval' / 'gate.json'} not found")
    if not gate.passed:
        raise GateError("the release gate failed: " + "; ".join(gate.reasons or ["no reason recorded"]))
    adapter = cfg.work_dir / gate.final_model / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise GateError(f"the {gate.final_model} adapter that eval measured is missing: {adapter}")
    if fingerprint(cfg, adapter) != gate.fingerprint:
        raise GateError(f"the {gate.final_model} adapter changed since eval (or the system prompt or eval.max_tokens "
                        f"did): run the eval stage again")
    return gate.final_model, adapter
