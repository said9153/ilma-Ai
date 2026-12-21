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


def check_licenses(specs: list[DatasetSpec], fetch_license: Callable[[str], str | list[str] | None]) -> None:
    """card-এ একাধিক লাইসেন্স থাকলে সবগুলোই অনুমোদিত হতে হবে, আর config-এরটা তার মধ্যে থাকতে হবে।"""
    for spec in specs:
        declared = normalize_license(spec.license)
        if declared not in ALLOWED_LICENSES:
            raise LicenseError(
                f"{spec.name}: license '{declared}' is not allowed (allowed: {sorted(ALLOWED_LICENSES)})")
        card = fetch_license(spec.hf_id)
        card_list = [card] if isinstance(card, str) else list(card or [])
        card_set = {normalize_license(c) for c in card_list if isinstance(c, str) and c.strip()}
        if not card_set:
            raise LicenseError(f"{spec.name}: dataset card for {spec.hf_id} has no license")
        bad = sorted(card_set - ALLOWED_LICENSES)
        if bad:
            raise LicenseError(
                f"{spec.name}: config says '{declared}' but the dataset card lists {bad}, which is not allowed")
        if declared not in card_set:
            raise LicenseError(
                f"{spec.name}: config says '{declared}' but the dataset card says {sorted(card_set)}")
