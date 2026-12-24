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
    "google_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}"),
    "stripe_key": re.compile(r"\b(?:sk|rk)_live_[0-9A-Za-z]{16,}"),
    # BEGIN লাইনের পরে (ঐচ্ছিক header-এর পর) আসল base64 থাকলে তবেই key; শুধু BEGIN লেখা কোড না
    "private_key": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[ \t]*\r?\n(?:[A-Za-z-]+:[^\n]*\r?\n)*\s*[A-Za-z0-9+/=]{40,}"),
}

_ASSIGNED = re.compile(
    r"(?i)\b\w*(?:api[_-]?key|secret|passw(?:or)?d|token)\w*\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']")

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,}|localhost)\b")
_SAFE_DOMAINS = {"example.com", "example.org", "example.net", "test.com", "localhost"}
_SAFE_LOCALS = {"user", "you", "name", "test", "noreply", "git"}
# "icon@2x.png"-এর মতো ফাইলের নাম email না
_FILE_EXTS = {"png", "jpg", "jpeg", "gif", "svg", "webp", "ico", "js", "ts", "css", "html", "json", "py", "md", "txt"}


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
        tld = domain.rsplit(".", 1)[-1]
        if domain not in _SAFE_DOMAINS and local not in _SAFE_LOCALS and tld not in _FILE_EXTS:
            found.append("email")
            break
    return found
