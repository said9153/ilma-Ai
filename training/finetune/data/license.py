"""লাইসেন্স যাচাই: শুধু ব্যবসায় ব্যবহার করা যায় এমন ডেটা। কোনো ডেটা নামানোর আগেই চলে।"""

from __future__ import annotations

from typing import Callable

from finetune.config import DatasetSpec

ALLOWED_LICENSES = frozenset({
    "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
    "cc-by-4.0", "cc0-1.0", "odc-by", "unlicense",
})


class LicenseError(RuntimeError):
    """লাইসেন্স অনুমোদিত না, অথবা config আর dataset card মেলে না।"""


def normalize_license(s: str) -> str:
    return s.strip().lower()


def check_licenses(specs: list[DatasetSpec], fetch_license: Callable[[str], str | None]) -> None:
    for spec in specs:
        declared = normalize_license(spec.license)
        if declared not in ALLOWED_LICENSES:
            raise LicenseError(
                f"{spec.name}: license '{declared}' is not allowed (allowed: {sorted(ALLOWED_LICENSES)})")
        card = fetch_license(spec.hf_id)
        if card is None:
            raise LicenseError(f"{spec.name}: dataset card for {spec.hf_id} has no license")
        if normalize_license(card) != declared:
            raise LicenseError(
                f"{spec.name}: config says '{declared}' but the dataset card says '{normalize_license(card)}'")
