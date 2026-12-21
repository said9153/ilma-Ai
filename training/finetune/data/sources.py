"""ডেটাসেটের এক একটা সারি (row) থেকে Example বানানো। আসল ডাউনলোড শুধু GPU মেশিনে হয়।"""

from __future__ import annotations

import os
from typing import Callable, Iterable, Iterator

from finetune.config import DatasetSpec
from finetune.data.schema import Example

Loader = Callable[[DatasetSpec], Iterable[dict]]

ROLES = ("system", "user", "assistant")


def _str(row: dict, key: str) -> str | None:
    v = row.get(key)
    return v if isinstance(v, str) else None


def _messages(spec: DatasetSpec, row: dict) -> list[dict[str, str]] | None:
    raw = row.get(spec.fields.get("messages", "messages"))
    if not isinstance(raw, list) or not raw:
        return None
    out = []
    for m in raw:
        if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
            return None
        out.append({"role": m["role"], "content": m["content"]})
    return out


def row_to_example(spec: DatasetSpec, row: dict, index: int) -> Example | None:
    """ভাঙা বা অসম্পূর্ণ সারি হলে None।"""
    if not isinstance(row, dict):
        return None
    f = spec.fields
    language = None
    if spec.format == "messages":
        messages = _messages(spec, row)
    elif spec.format == "instruction":
        q, a = _str(row, f.get("instruction", "instruction")), _str(row, f.get("response", "response"))
        messages = [{"role": "user", "content": q}, {"role": "assistant", "content": a}] if q and a else None
    else:  # commit
        msg = _str(row, f.get("message", "message"))
        old = _str(row, f.get("old", "old_contents"))
        new = _str(row, f.get("new", "new_contents"))
        lang = _str(row, f.get("lang", "lang")) or ""
        if msg is None or old is None or not new:
            messages = None
        else:
            messages = [
                {"role": "user", "content": f"{msg}\n\n```{lang}\n{old}\n```"},
                {"role": "assistant", "content": f"```{lang}\n{new}\n```"},
            ]
            language = lang or None
    if messages is None:
        return None
    return Example(id=f"{spec.name}:{index}", source=spec.name, messages=messages, language=language)


def iter_examples(spec: DatasetSpec, loader: Loader) -> Iterator[Example | None]:
    for i, row in enumerate(loader(spec)):
        if spec.max_rows is not None and i >= spec.max_rows:
            break
        yield row_to_example(spec, row, i)


def hf_loader(spec: DatasetSpec) -> Iterable[dict]:
    """Hugging Face থেকে streaming-এ পড়া। token লাগলে HF_TOKEN environment variable থেকে।"""
    from datasets import load_dataset

    return load_dataset(spec.hf_id, split=spec.split, streaming=True, token=os.getenv("HF_TOKEN"))


def hf_fetch_license(hf_id: str) -> str | None:
    from huggingface_hub import dataset_info

    card = dataset_info(hf_id, token=os.getenv("HF_TOKEN")).card_data
    lic = card.get("license") if card else None
    if isinstance(lic, list):
        lic = lic[0] if lic else None
    return lic
