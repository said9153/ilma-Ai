"""ডেটায় কারো password, API key, private key বা email থাকলে খুঁজে বের করে, যাতে মডেল সেগুলো মুখস্থ না করে।

কোডের সাধারণ নমুনা (os.getenv(...), "<YOUR_KEY>", "xxxxxxxx") ধরা হয় না।
"""

from __future__ import annotations

import re

_PATTERNS = {
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{60,})\b"),
    "openai_key": re.compile(r"\bsk-[A-Za-z0-9_-]{32,}"),
    "slack_token": re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
}

_ASSIGNED = re.compile(
    r"(?i)\b(?:api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']")

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,}|localhost)\b")
_SAFE_DOMAINS = {"example.com", "example.org", "example.net", "test.com", "localhost"}
_SAFE_LOCALS = {"user", "you", "name", "test", "noreply"}


def _is_placeholder(value: str) -> bool:
    return (
        any(c in value for c in "<>{}$")
        or value.lower().startswith("your")
        or len(set(value)) == 1
    )


def find_secrets(text: str) -> list[str]:
    """যে ধরনের গোপন তথ্য পাওয়া গেছে তার তালিকা; খালি তালিকা মানে পরিষ্কার।"""
    found = [kind for kind, rx in _PATTERNS.items() if rx.search(text)]
    if any(not _is_placeholder(m.group(1)) for m in _ASSIGNED.finditer(text)):
        found.append("assigned_secret")
    for m in _EMAIL.finditer(text):
        local, domain = m.group(1).lower(), m.group(2).lower()
        if domain not in _SAFE_DOMAINS and local not in _SAFE_LOCALS:
            found.append("email")
            break
    return found
