"""ডেটাসেটের এক একটা সারি (row) থেকে Example বানানো। আসল ডাউনলোড শুধু GPU মেশিনে হয়।"""

from __future__ import annotations

import logging
import os
from typing import Callable, Iterable, Iterator

from finetune.config import DatasetSpec
from finetune.data.schema import Example

log = logging.getLogger("finetune.data")

# (spec, subset, split) → সারিগুলো
Loader = Callable[[DatasetSpec, "str | None", str], Iterable[dict]]

ROLES = ("system", "user", "assistant")


def _str(row: dict, key: str) -> str | None:
    v = row.get(key)
    return v if isinstance(v, str) else None


def _nonblank(row: dict, key: str) -> str | None:
    v = _str(row, key)
    return v if v and v.strip() else None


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
        q, a = _nonblank(row, f.get("instruction", "instruction")), _nonblank(row, f.get("response", "response"))
        messages = [{"role": "user", "content": q}, {"role": "assistant", "content": a}] if q and a else None
    elif spec.format == "text":
        t = _nonblank(row, f.get("text", "text"))
        messages = [{"role": "user", "content": t}] if t else None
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


def iter_rows(spec: DatasetSpec, loader: Loader) -> Iterator[tuple[str, dict]]:
    """সব subset আর split-এর কাঁচা সারি, প্রতিটার id-সহ; max_rows মোট সারির সীমা (subset-গুলোতে সমান ভাগ)।"""
    splits = spec.splits()
    subsets = spec.subsets or [None]
    for k, subset in enumerate(subsets):
        # max_rows সব subset-এ সমান ভাগ, যাতে প্রথম subset একাই সব নিয়ে না নেয়
        limit = None
        if spec.max_rows is not None:
            limit = spec.max_rows // len(subsets) + (1 if k < spec.max_rows % len(subsets) else 0)
        read = 0
        for split in splits:
            parts = [spec.name] + ([subset] if subset else []) + ([split] if len(splits) > 1 or subset else [])
            prefix = ":".join(parts)
            if limit is not None and read >= limit:
                break
            for i, row in enumerate(loader(spec, subset, split)):
                if limit is not None and read >= limit:
                    break
                read += 1
                yield f"{prefix}:{i}", row


def iter_examples(spec: DatasetSpec, loader: Loader) -> Iterator[Example | None]:
    """সব subset আর split পড়া; max_rows মোট সারির সীমা।"""
    for row_id, row in iter_rows(spec, loader):
        ex = row_to_example(spec, row, int(row_id.rsplit(":", 1)[1]))
        if ex is not None:
            ex.id = row_id
        yield ex


def hf_loader(spec: DatasetSpec, subset: str | None, split: str) -> Iterable[dict]:
    """Hugging Face থেকে streaming-এ পড়া। token লাগলে HF_TOKEN environment variable থেকে।"""
    from datasets import load_dataset

    kw = {"split": split, "streaming": True, "token": os.getenv("HF_TOKEN")}
    try:
        return load_dataset(spec.hf_id, subset, **kw)
    except RuntimeError as e:
        # datasets 4.x পুরনো loading script (যেমন commitpackft.py) চালায় না; Hugging Face প্রতিটা
        # dataset-এর একটা parquet কপি রাখে, সেখান থেকে পড়া
        if "Dataset scripts are no longer supported" not in str(e):
            raise
        log.warning("%s uses a loading script; reading Hugging Face's parquet copy instead", spec.hf_id)
        return load_dataset(spec.hf_id, subset, revision="refs/convert/parquet", **kw)


def hf_fetch_license(hf_id: str) -> str | list[str] | None:
    """dataset card-এর লাইসেন্স; একাধিক থাকলে পুরো তালিকা।"""
    from huggingface_hub import dataset_info

    card = dataset_info(hf_id, token=os.getenv("HF_TOKEN")).card_data
    return card.get("license") if card is not None else None
