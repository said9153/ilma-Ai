"""data/val.jsonl-এ প্রতি ভাষায় held-out loss: base একবার লোড হয়, adapter বদলে বদলে মাপা হয়।

শুধু উত্তরের (completion) token-এর loss গোনা হয়, prompt-এর না, SFT-এর মতোই।
একটা ভাষার loss = সেই ভাষার সব উত্তর-token-এর গড় negative log-likelihood (token-weighted)।
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from finetune.config import Config
from finetune.data.schema import Example, read_jsonl
from finetune.sft.convert import to_prompt_completion

BASE = "base"


def _rows_by_language(cfg: Config) -> dict[str, list[dict]]:
    """ভাষা → সারি (prompt/completion), id অনুযায়ী সাজানো প্রথম loss_max_rows-টা।"""
    path = cfg.work_dir / "data" / "val.jsonl"
    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    if path.exists():
        for d in read_jsonl(path):
            ex = Example.from_dict(d)
            r = to_prompt_completion(ex)
            if r is not None:
                groups[ex.language or "unknown"].append((ex.id, r))
    out = {}
    for lang, items in sorted(groups.items()):
        items.sort(key=lambda t: t[0])
        out[lang] = [r for _, r in items[: cfg.eval.loss_max_rows]]
    return out


def _encode(tok, row: dict, max_length: int) -> tuple[list[int], int]:
    """(token id, prompt-এর দৈর্ঘ্য)। TRL-এর মতো: prompt + generation prompt, তারপর উত্তর।"""
    prompt = tok.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(row["prompt"] + row["completion"], tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"]
    if ids[: len(p_ids)] != p_ids:  # template prompt-টা উপসর্গ হিসেবে না রাখলে, text দিয়ে ভাগ
        ids = p_ids + tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
    return ids[:max_length], min(len(p_ids), max_length)


def _sum_nll(model, tok, rows: list[dict], cfg: Config) -> tuple[float, int]:
    """সারিগুলোর উত্তর-token-এর মোট NLL আর token সংখ্যা।"""
    import torch

    total, count = 0.0, 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    device = next(model.parameters()).device
    for start in range(0, len(rows), cfg.eval.loss_batch_size):
        batch = [_encode(tok, r, cfg.sft.max_length) for r in rows[start: start + cfg.eval.loss_batch_size]]
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)
        labels = torch.full((len(batch), width), -100, dtype=torch.long)
        for i, (ids, p_len) in enumerate(batch):
            input_ids[i, : len(ids)] = torch.tensor(ids)
            attention[i, : len(ids)] = 1
            labels[i, p_len: len(ids)] = torch.tensor(ids[p_len:], dtype=torch.long)
        logits = model(input_ids=input_ids.to(device), attention_mask=attention.to(device)).logits.float()
        shift_logits, shift_labels = logits[:, :-1], labels[:, 1:].to(device)
        nll = torch.nn.functional.cross_entropy(
            shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1),
            ignore_index=-100, reduction="sum")
        total += float(nll)
        count += int((shift_labels != -100).sum())
    return total, count


def _losses(model, tok, groups: dict[str, list[dict]], cfg: Config) -> dict[str, tuple[float, int]]:
    out = {}
    for lang, rows in groups.items():
        total, count = _sum_nll(model, tok, rows, cfg)
        if count:
            out[lang] = (total / count, len(rows))
    return out


def scored_tokens(cfg: Config, rows: list[dict]) -> int:
    """এই সারিগুলোর কতগুলো token loss-এ গোনা হয় (test আর report-এর জন্য)।"""
    from finetune.sft.train import load_model
    _, tok = load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=False, seed=cfg.eval.seed)
    n = 0
    for d in rows:
        r = to_prompt_completion(Example.from_dict(d))
        if r is not None:
            ids, p_len = _encode(tok, r, cfg.sft.max_length)
            n += max(len(ids) - max(p_len, 1), 0)
    return n


def language_losses(cfg: Config, adapters: dict[str, Path | None]) -> dict[str, dict[str, tuple[float, int]]]:
    """মডেল → ভাষা → (গড় উত্তর-token NLL, সারি)। base সবসময় মাপা হয়; adapter None হলে সেই মডেল বাদ।"""
    import torch

    from finetune.sft.train import load_model

    groups = _rows_by_language(cfg)
    model, tok = load_model(cfg.base_model, bf16=cfg.sft.bf16, quantize_4bit=False, seed=cfg.eval.seed)
    named = {name: Path(p) for name, p in adapters.items() if name != BASE and p is not None}
    result: dict[str, dict[str, tuple[float, int]]] = {}
    with torch.no_grad():
        if not named:
            model.eval()
            result[BASE] = _losses(model, tok, groups, cfg)
        else:
            from peft import PeftModel
            peft_model = None
            for name, path in named.items():
                if peft_model is None:
                    peft_model = PeftModel.from_pretrained(model, str(path), adapter_name=name)
                else:
                    peft_model.load_adapter(str(path), adapter_name=name)
            peft_model.eval()
            with peft_model.disable_adapter():
                result[BASE] = _losses(peft_model, tok, groups, cfg)
            for name in named:
                peft_model.set_adapter(name)
                result[name] = _losses(peft_model, tok, groups, cfg)

    out_path = cfg.work_dir / "eval" / "loss.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({m: {lang: list(v) for lang, v in langs.items()}
                                    for m, langs in result.items()}, indent=2), encoding="utf-8")
    return result
